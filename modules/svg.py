"""SVG post-processing: extraction, structural/reference repair, validation, cropping, and rasterising."""
import difflib
import io
import logging
import re
from xml.etree import ElementTree

import numpy as np
import torch
from PIL import Image

SVG_RE = re.compile(r"<svg\b.*?</svg>", re.DOTALL)
TAG_RE = re.compile(r"<(/?)([A-Za-z][\w:.-]*)([^>]*?)(/?)>")
DEF_ID_RE = re.compile(r"<([A-Za-z][\w:.-]*)\b[^>]*?\bid=\"([^\"]+)\"")
URL_REF_RE = re.compile(r"url\(#([^)\s\"']+)\)")
HREF_REF_RE = re.compile(r'(\b(?:xlink:)?href=")#([^"]+)"')
VIEW = 1024.0  # the model draws on a 1024 x 1024 canvas covering the padded 2048 px square

_PAINT_TAGS = {"linearGradient", "radialGradient", "pattern"}
_CLIP_TAGS = {"clipPath", "mask", "filter"}


def extract_svg(raw, repair=True):
    """Returns (svg, complete). Takes the first <svg ...>...</svg> span; when generation stopped early
    (token limit) the open tags are closed so a partial drawing still renders. When repair=True, also
    fixes malformed inner tags, loop spam, and undefined url(#...) / href="#..." references."""
    match = SVG_RE.search(raw)
    if match:
        svg = match.group()
        return (repair_svg(svg) if repair else svg), True
    start = raw.find("<svg")
    if start < 0:
        return "", False
    svg = _close_partial(raw[start:])
    return (repair_svg(svg) if repair else svg), False


def _close_partial(text):
    text = text[: text.rfind(">") + 1] if ">" in text else ""
    stack = []
    for m in TAG_RE.finditer(text):
        closing, name, _, selfclose = m.groups()
        if selfclose:
            continue
        if closing:
            if name in stack:
                while stack and stack.pop() != name:
                    pass
        else:
            stack.append(name)
    return text + "".join(f"</{name}>" for name in reversed(stack))


def _dedup_repeated_lines(svg):
    """Collapses degenerate generation loops where the exact same element line repeats consecutively."""
    lines = svg.splitlines()
    out = []
    prev = None
    for line in lines:
        s = line.strip()
        if len(s) > 40 and s == prev and not s.startswith("</"):
            continue
        prev = s
        out.append(line)
    return "\n".join(out)


_LEAF_SVG_TAGS = {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon", "use", "stop"}


def _balance_xml_tags(svg):
    """Repairs malformed closers (e.g. '</defs>>', unclosed '<g>' before '</svg>', stray closers,
    unclosed attribute quotes before '<') using a deterministic tag stack."""
    svg = re.sub(r'="([^"<>]*)(?=<)', r'="\1"/>', svg)
    svg = re.sub(r"(</[A-Za-z][\w:.-]*\s*>)+>", lambda m: m.group(0)[:-1], svg)
    svg = re.sub(r"/>\s*>", "/>", svg)

    parts = []
    stack = []
    pos = 0
    for m in TAG_RE.finditer(svg):
        start, end = m.span()
        parts.append(svg[pos:start])
        closing, name, attrs, selfclose = m.groups()
        tag_text = m.group(0)
        if selfclose or name.startswith("?") or name.startswith("!"):
            parts.append(tag_text)
        elif not closing:
            stack.append(name)
            parts.append(tag_text)
        else:
            if name in stack:
                while stack and stack[-1] != name:
                    parts.append(f"</{stack.pop()}>")
                stack.pop()
                parts.append(tag_text)
            else:
                pass
        pos = end
    parts.append(svg[pos:])
    while stack:
        parts.append(f"</{stack.pop()}>")
    return "".join(parts)


def _best_id_match(missing, candidates):
    if not candidates:
        return None
    low = missing.lower()
    # Split camelCase / kebab-case / snake_case into tokens
    toks = set(re.findall(r"[a-z]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", missing).lower()))
    best_id, best_score = None, -1.0
    for cid in candidates:
        ctoks = set(re.findall(r"[a-z]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", cid).lower()))
        overlap = len(toks & ctoks) / max(len(toks | ctoks), 1)
        seq = difflib.SequenceMatcher(None, low, cid.lower()).ratio()
        # Strong bonus for matching color/material root word (e.g. whiteTop -> whitePlastic)
        prefix_bonus = 0.25 if (toks and ctoks and next(iter(re.findall(r"[a-z]+", low)), "") == next(iter(re.findall(r"[a-z]+", cid.lower())), "")) else 0.0
        score = 0.5 * overlap + 0.5 * seq + prefix_bonus
        if score > best_score:
            best_score = score
            best_id = cid
    return best_id if best_score >= 0.35 else None


def _fix_missing_refs(svg):
    """Maps undefined url(#id) / href="#id" references to the closest defined id of compatible type
    so shapes do not vanish transparently in resvg."""
    defined = {}
    for m in DEF_ID_RE.finditer(svg):
        tag, cid = m.group(1), m.group(2)
        defined[cid] = tag
    if not defined:
        return svg

    paint_ids = [cid for cid, tag in defined.items() if tag in _PAINT_TAGS]
    clip_ids = [cid for cid, tag in defined.items() if tag in _CLIP_TAGS]
    all_ids = list(defined.keys())

    def _sub_url(m):
        ref = m.group(1)
        if ref in defined:
            return m.group(0)
        # Prefer paint servers for fill/stroke url(#...)
        cand = _best_id_match(ref, paint_ids) or _best_id_match(ref, clip_ids) or _best_id_match(ref, all_ids)
        if cand is not None:
            return f"url(#{cand})"
        return "none"

    svg = URL_REF_RE.sub(_sub_url, svg)

    def _sub_href(m):
        prefix, ref = m.group(1), m.group(2)
        if ref in defined:
            return m.group(0)
        cand = _best_id_match(ref, all_ids)
        if cand is not None:
            return f'{prefix}#{cand}"'
        return m.group(0)

    svg = HREF_REF_RE.sub(_sub_href, svg)
    return svg


def _dedup_tag_attrs(svg):
    """Removes duplicate attributes within the same XML start tag (e.g. two 'fill=' or 'width='),
    keeping the last value so XML parsers and resvg accept the tag."""
    attr_re = re.compile(r'\s+([A-Za-z_:][\w:.-]*)\s*=\s*"([^"]*)"')

    def _clean_tag(m):
        tag_str = m.group(0)
        if tag_str.startswith("</") or tag_str.startswith("<?") or tag_str.startswith("<!"):
            return tag_str
        attrs = list(attr_re.finditer(tag_str))
        if len(attrs) <= 1:
            return tag_str
        names = [a.group(1) for a in attrs]
        if len(names) == len(set(names)):
            return tag_str
        # Keep the last occurrence of each duplicate attribute
        last_idx = {n: i for i, n in enumerate(names)}
        out = []
        pos = 0
        for i, a in enumerate(attrs):
            out.append(tag_str[pos : a.start()])
            if last_idx[a.group(1)] == i:
                out.append(a.group(0))
            pos = a.end()
        out.append(tag_str[pos:])
        return "".join(out)

    return TAG_RE.sub(_clean_tag, svg)


def repair_svg(svg):
    """Sanitizes common autoregressive SVG defects: loop-spammed lines, unbalanced tags,
    stray brackets, duplicate attributes, and undefined <defs> references."""
    if not svg or "<svg" not in svg:
        return svg
    svg = _dedup_repeated_lines(svg)
    svg = _dedup_tag_attrs(svg)
    svg = _fix_missing_refs(svg)
    if not is_valid(svg):
        repaired = _balance_xml_tags(svg)
        if is_valid(repaired):
            svg = repaired
        else:
            # Strip stray unescaped ampersands or control chars and re-balance
            cleaned = re.sub(r"&(?!amp;|lt;|gt;|quot;|apos;|#\d+;|#x[0-9a-fA-F]+;)", "&amp;", repaired)
            cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", cleaned)
            if is_valid(cleaned):
                svg = cleaned
    return svg


def is_valid(svg):
    try:
        ElementTree.fromstring(svg)
        return True
    except ElementTree.ParseError:
        return False


def crop_to_frame(svg, box, padded=2048):
    """Re-frames the SVG to the original image area inside the padded square (drops the gray bars).
    box = (left, top, w, h) in padded-pixel units."""
    s = VIEW / padded
    left, top, w, h = (v * s for v in box)
    head = re.match(r"<svg\b[^>]*>", svg)
    if not head:
        return svg
    tag = head.group()
    new = re.sub(r'\sviewBox="[^"]*"', "", tag)
    new = re.sub(r'\swidth="[^"]*"', "", new)
    new = re.sub(r'\sheight="[^"]*"', "", new)
    fmt = lambda v: f"{v:.2f}".rstrip("0").rstrip(".")
    new = new[:-1].rstrip("/").rstrip() + f' width="{fmt(w)}" height="{fmt(h)}" viewBox="{fmt(left)} {fmt(top)} {fmt(w)} {fmt(h)}">'
    return new + svg[len(tag):]


def svg_size(svg):
    m = re.search(r'viewBox="\s*([-\d.eE]+)[\s,]+([-\d.eE]+)[\s,]+([-\d.eE]+)[\s,]+([-\d.eE]+)', svg)
    if m:
        return float(m.group(3)), float(m.group(4))
    w = re.search(r'\swidth="([\d.]+)', svg)
    h = re.search(r'\sheight="([\d.]+)', svg)
    return (float(w.group(1)) if w else VIEW, float(h.group(1)) if h else VIEW)


def svg_viewbox(svg):
    m = re.search(r'viewBox="\s*([-\d.eE]+)[\s,]+([-\d.eE]+)[\s,]+([-\d.eE]+)[\s,]+([-\d.eE]+)', svg)
    if m:
        return tuple(float(m.group(i)) for i in range(1, 5))
    w, h = svg_size(svg)
    return (0.0, 0.0, w, h)


def rasterize_rgb(svg, width, height, background="#ffffff"):
    """SVG -> uint8 RGB numpy array (H, W, 3) and success flag."""
    png = None
    try:
        import resvg_py

        png = bytes(resvg_py.svg_to_bytes(svg_string=svg, width=int(width), height=int(height), background=background))
    except ImportError:
        try:
            import fitz

            doc = fitz.open(stream=svg.encode("utf-8"), filetype="svg")
            page = doc[0]
            zoom = width / page.rect.width
            png = page.get_pixmap(matrix=fitz.Matrix(zoom, height / page.rect.height), alpha=False).tobytes("png")
        except ImportError:
            logging.warning("UnlimitedSVG: install resvg-py to rasterise SVGs (pip install resvg-py).")
    except Exception as e:
        logging.warning("UnlimitedSVG: could not rasterise SVG: %s", e)
    if png is None:
        return np.full((int(height), int(width), 3), 255, dtype=np.uint8), False
    img = Image.open(io.BytesIO(png)).convert("RGBA")
    bg = Image.new("RGBA", img.size, background)
    img = Image.alpha_composite(bg, img).convert("RGB")
    if img.size != (int(width), int(height)):
        img = img.resize((int(width), int(height)), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.uint8), True


def rasterize(svg, width, height, background="#ffffff"):
    """SVG -> float tensor (H, W, 3) in [0, 1]. Uses resvg (resvg-py), falling back to PyMuPDF if present."""
    rgb, _ = rasterize_rgb(svg, width, height, background)
    return torch.from_numpy(rgb.astype(np.float32) / 255.0)
