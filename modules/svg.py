"""SVG post-processing: extraction, validation, cropping back to the input frame, and rasterising."""
import io
import logging
import re
from xml.etree import ElementTree

import numpy as np
import torch
from PIL import Image

SVG_RE = re.compile(r"<svg\b.*?</svg>", re.DOTALL)
VIEW = 1024.0  # the model draws on a 1024 x 1024 canvas covering the padded 2048 px square


def extract_svg(raw):
    """Returns (svg, complete). Upstream takes the first <svg ...>...</svg> span; when generation stopped early
    (token limit) the open tags are closed so a partial drawing still renders."""
    match = SVG_RE.search(raw)
    if match:
        return match.group(), True
    start = raw.find("<svg")
    if start < 0:
        return "", False
    return _close_partial(raw[start:]), False


def _close_partial(text):
    text = text[: text.rfind(">") + 1] if ">" in text else ""
    stack = []
    for m in re.finditer(r"<(/?)([A-Za-z][\w:.-]*)[^>]*?(/?)>", text):
        closing, name, selfclose = m.group(1), m.group(2), m.group(3)
        if selfclose:
            continue
        if closing:
            if name in stack:
                while stack and stack.pop() != name:
                    pass
        else:
            stack.append(name)
    return text + "".join(f"</{name}>" for name in reversed(stack))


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


def rasterize(svg, width, height, background="#ffffff"):
    """SVG -> float tensor (H, W, 3) in [0, 1]. Uses resvg (resvg-py), falling back to PyMuPDF if present."""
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
    except Exception as e:  # invalid / partial SVG
        logging.warning("UnlimitedSVG: could not rasterise SVG: %s", e)
    if png is None:
        return torch.ones(int(height), int(width), 3)
    img = Image.open(io.BytesIO(png)).convert("RGBA")
    bg = Image.new("RGBA", img.size, background)
    img = Image.alpha_composite(bg, img).convert("RGB")
    if img.size != (int(width), int(height)):
        img = img.resize((int(width), int(height)), Image.Resampling.LANCZOS)
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
