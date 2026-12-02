"""Post-generation SVG refinement:
1. Fast 24-bit ID-map color & gradient stop optimization (snaps wrong fills/gradients to target pixels
   while preserving 100% clean, editable SVG geometry and structure).
2. Error-guided region completion (detects unfinished / high-error regions, vectorizes high-res crops,
   and splices them cleanly via namespaced <defs> + <clipPath>, strictly gated by visual score).
"""
import copy
import logging
import re
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from .model import generate_svg_refinement, generate_svg_text, padding_box
from .scoring import score_svg, spatial_error_map
from .svg import crop_to_frame, extract_svg, is_valid, rasterize_rgb, repair_svg, svg_viewbox

_SVG_NS = "http://www.w3.org/2000/svg"
_XLINK_NS = "http://www.w3.org/1999/xlink"
ET.register_namespace("", _SVG_NS)
ET.register_namespace("xlink", _XLINK_NS)

_DRAWABLE_TAGS = {"path", "rect", "circle", "ellipse", "polygon", "polyline"}
_SKIP_CONTAINERS = {"defs", "clipPath", "mask", "pattern", "symbol", "marker"}
_HEX_RE = re.compile(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_URL_RE = re.compile(r"^url\(#([^)]+)\)$")


def _local_tag(tag):
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _parse_hex(color):
    if not color:
        return None
    s = color.strip()
    m = _HEX_RE.match(s)
    if not m:
        named = {"white": "#ffffff", "black": "#000000", "red": "#ff0000", "green": "#008000", "blue": "#0000ff"}
        s = named.get(s.lower())
        if not s:
            return None
        m = _HEX_RE.match(s)
    h = m.group(1)
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32)


def _to_hex(rgb):
    r, g, b = [int(np.clip(round(float(v)), 0, 255)) for v in rgb]
    return f"#{r:02x}{g:02x}{b:02x}"


def _parse_float(val, default):
    if val is None:
        return default
    s = str(val).strip()
    try:
        if s.endswith("%"):
            return float(s[:-1]) / 100.0
        return float(s)
    except ValueError:
        return default


def _collect_drawables(root):
    """Walks the SVG tree and returns list of (elem, effective_opacity, inherited_fill, inherited_stroke)."""
    items = []

    def walk(node, eff_op, inh_fill, inh_stroke):
        tag = _local_tag(node.tag)
        if tag in _SKIP_CONTAINERS:
            return
        op = eff_op * _parse_float(node.get("opacity"), 1.0)
        fill = node.get("fill") if node.get("fill") is not None else inh_fill
        stroke = node.get("stroke") if node.get("stroke") is not None else inh_stroke
        if tag in _DRAWABLE_TAGS:
            items.append((node, op, fill, stroke))
        for child in node:
            walk(child, op, fill, stroke)

    walk(root, 1.0, "#000000", "none")
    return items


def _build_id_map_svg(root, n_items):
    """Creates a clone of `root` where drawable item i (1..n_items) renders in flat 24-bit color #RRGGBB
    so a single resvg pass yields the exact occlusion-aware visible pixel ownership map."""
    clone = copy.deepcopy(root)
    idx = [0]

    def rewrite(node):
        tag = _local_tag(node.tag)
        if tag in _SKIP_CONTAINERS:
            return
        # Remove opacity / filters / blend modes on containers so ID colors are never blended
        for attr in ("opacity", "fill-opacity", "stroke-opacity", "filter", "style"):
            if attr in node.attrib:
                del node.attrib[attr]
        if tag in _DRAWABLE_TAGS:
            idx[0] += 1
            cid = idx[0]
            hex_id = f"#{cid:06x}"
            fill = (node.get("fill") or "").strip().lower()
            stroke = (node.get("stroke") or "").strip().lower()
            node.set("shape-rendering", "crispEdges")
            if fill == "none" and stroke and stroke != "none":
                node.set("fill", "none")
                node.set("stroke", hex_id)
            else:
                node.set("fill", hex_id)
                node.set("stroke", "none")
        for child in node:
            rewrite(child)

    rewrite(clone)
    return ET.tostring(clone, encoding="unicode")


def _gradient_has_alpha_fade(grad_elem):
    """True if any stop in this gradient fades to semi-transparency (glows, sparkles, soft shadows)."""
    for s in grad_elem:
        if _local_tag(s.tag) == "stop" and _parse_float(s.get("stop-opacity"), 1.0) < 0.65:
            return True
    return False


def _fit_gradient_stops(grad_elem, ys, xs, tgt_pixels, strength=0.85):
    """Fits the <stop> colors of a linearGradient or radialGradient directly from target pixels (N, 3)
    at image coords (ys, xs) using smooth kernel regression along the gradient axis."""
    if _gradient_has_alpha_fade(grad_elem):
        return False
    stops = [c for c in grad_elem if _local_tag(c.tag) == "stop"]
    if not stops or len(tgt_pixels) < 16:
        return False

    y0, y1 = float(ys.min()), float(ys.max())
    x0, x1 = float(xs.min()), float(xs.max())
    bw, bh = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    u = (xs.astype(np.float32) - x0) / bw
    v = (ys.astype(np.float32) - y0) / bh

    tag = _local_tag(grad_elem.tag)
    if tag == "linearGradient":
        gx1 = _parse_float(grad_elem.get("x1"), 0.0)
        gy1 = _parse_float(grad_elem.get("y1"), 0.0)
        gx2 = _parse_float(grad_elem.get("x2"), 1.0)
        gy2 = _parse_float(grad_elem.get("y2"), 0.0)
        dx, dy = gx2 - gx1, gy2 - gy1
        denom = dx * dx + dy * dy
        if denom < 1e-6:
            t_pix = np.full_like(u, 0.5)
        else:
            t_pix = np.clip(((u - gx1) * dx + (v - gy1) * dy) / denom, 0.0, 1.0)
    else:
        cx = _parse_float(grad_elem.get("cx"), 0.5)
        cy = _parse_float(grad_elem.get("cy"), 0.5)
        r = max(_parse_float(grad_elem.get("r"), 0.5), 0.1)
        t_pix = np.clip(np.hypot(u - cx, v - cy) / r, 0.0, 1.0)

    offsets = [_parse_float(s.get("offset"), i / max(len(stops) - 1, 1)) for i, s in enumerate(stops)]
    sigma = max(0.14, 0.65 / max(len(stops), 2))
    changed = False
    for s, off in zip(stops, offsets):
        # Skip transparent fade stops so alpha fades (glows, shadows) stay intact
        if _parse_float(s.get("stop-opacity"), 1.0) < 0.75:
            continue
        cur = _parse_hex(s.get("stop-color"))
        if cur is None:
            continue
        w = np.exp(-0.5 * ((t_pix - off) / sigma) ** 2)
        w_sum = float(w.sum())
        if w_sum < 4.0:
            continue
        # Weighted mean RGB at this stop offset
        target_col = (tgt_pixels * w[:, None]).sum(axis=0) / w_sum
        new_col = cur + strength * (target_col - cur)
        if np.linalg.norm(new_col - cur) >= 4.0:
            s.set("stop-color", _to_hex(new_col))
            changed = True
    return changed


def _apply_color_pass(target_pil, svg_text, strength=0.85, eval_long_edge=512):
    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError:
        return svg_text, 0

    items = _collect_drawables(root)
    if not items:
        return svg_text, 0

    w, h = target_pil.size
    scale = eval_long_edge / max(w, h)
    ew, eh = max(64, round(w * scale)), max(64, round(h * scale))
    tgt = np.asarray(target_pil.convert("RGB").resize((ew, eh), Image.Resampling.LANCZOS), dtype=np.float32)
    ren, ok = rasterize_rgb(svg_text, ew, eh)
    if not ok:
        return svg_text, 0
    ren_f = ren.astype(np.float32)

    id_svg = _build_id_map_svg(root, len(items))
    id_rgb, id_ok = rasterize_rgb(id_svg, ew, eh, background="#000000")
    if not id_ok:
        return svg_text, 0

    id_map = (
        (id_rgb[..., 0].astype(np.int32) << 16)
        | (id_rgb[..., 1].astype(np.int32) << 8)
        | id_rgb[..., 2].astype(np.int32)
    )

    # Map gradient IDs in <defs>
    defs_elem = None
    grad_by_id = {}
    for el in root.iter():
        lt = _local_tag(el.tag)
        if lt == "defs" and defs_elem is None:
            defs_elem = el
        if lt in ("linearGradient", "radialGradient") and el.get("id"):
            grad_by_id[el.get("id")] = el

    # Group gradient usages so we can either clone a badly-mismatched shape's gradient or refine shared ones
    grad_users = {}
    n_edits = 0
    unique_ids, counts = np.unique(id_map, return_counts=True)
    count_lut = dict(zip(unique_ids.tolist(), counts.tolist()))

    for idx_1, (elem, eff_op, fill, stroke) in enumerate(items, start=1):
        px_count = count_lut.get(idx_1, 0)
        if px_count < 20:
            continue
        fill_op = eff_op * _parse_float(elem.get("fill-opacity"), 1.0)
        if fill_op < 0.72:
            continue  # preserve translucent shadow/highlight overlays

        mask = id_map == idx_1
        t_pix = tgt[mask]
        r_pix = ren_f[mask]
        t_med = np.median(t_pix, axis=0)
        r_med = np.median(r_pix, axis=0)
        err = float(np.linalg.norm(t_med - r_med))

        f_str = (fill or "").strip()
        m_url = _URL_RE.match(f_str)
        if m_url:
            gid = m_url.group(1)
            if gid in grad_by_id:
                grad_users.setdefault(gid, []).append((idx_1, elem, mask, t_pix, err))
        elif f_str and f_str.lower() != "none":
            cur = _parse_hex(f_str)
            if cur is not None and err >= 10.0:
                # Blend solid fill directly toward target median RGB
                new_col = cur + strength * (t_med - cur)
                elem.set("fill", _to_hex(new_col))
                n_edits += 1

    # Refine gradients: clone & refit outliers (e.g. hot-pink bottle wrongly assigned #whitePlastic!),
    # and gently refine shared gradients across their matching shapes.
    clone_counter = 0
    for gid, users in grad_users.items():
        grad = grad_by_id[gid]
        if len(users) == 1:
            idx_1, elem, mask, t_pix, err = users[0]
            if err >= 8.0:
                ys, xs = np.nonzero(mask)
                if _fit_gradient_stops(grad, ys, xs, t_pix, strength=strength):
                    n_edits += 1
        else:
            # Separate severe per-shape color mismatches (outliers) from shapes that agree with this gradient
            normal_masks = []
            for idx_1, elem, mask, t_pix, err in users:
                if err >= 28.0 and defs_elem is not None:
                    clone_counter += 1
                    new_gid = f"{gid}_fix{clone_counter}"
                    cloned = copy.deepcopy(grad)
                    cloned.set("id", new_gid)
                    ys, xs = np.nonzero(mask)
                    if _fit_gradient_stops(cloned, ys, xs, t_pix, strength=min(1.0, strength + 0.1)):
                        defs_elem.append(cloned)
                        elem.set("fill", f"url(#{new_gid})")
                        n_edits += 1
                else:
                    normal_masks.append(mask)
            if normal_masks:
                combined = np.logical_or.reduce(normal_masks)
                if combined.sum() >= 30:
                    ys, xs = np.nonzero(combined)
                    if _fit_gradient_stops(grad, ys, xs, tgt[combined], strength=strength * 0.7):
                        n_edits += 1

    if n_edits == 0:
        return svg_text, 0
    out_svg = ET.tostring(root, encoding="unicode")
    return out_svg, n_edits


def optimize_svg_colors(target_pil, svg_text, strength=0.85, eval_long_edge=512, use_lpips=True):
    """Refines solid fills and gradient stops to match target_pil while keeping 100% editable SVG.
    Strictly gated: returns refined SVG only if visual composite score improves."""
    if not svg_text or strength <= 0.0 or not is_valid(svg_text):
        return svg_text, {"applied": False, "edits": 0}
    base_score = score_svg(target_pil, svg_text, eval_long_edge=384, use_lpips=use_lpips)
    best_svg = svg_text
    best_score = base_score
    best_edits = 0
    for s in (strength, strength * 0.5):
        cand, edits = _apply_color_pass(target_pil, svg_text, strength=s, eval_long_edge=eval_long_edge)
        if edits == 0 or not is_valid(cand):
            continue
        sc = score_svg(target_pil, cand, eval_long_edge=384, use_lpips=use_lpips)
        if sc["composite"] > best_score["composite"] + 0.05:
            best_svg = cand
            best_score = sc
            best_edits = edits
            break  # full strength worked cleanly
    applied = best_svg is not svg_text
    if applied:
        logging.info(
            "UnlimitedSVG color polish: %d edits, composite %.2f -> %.2f (dE %.2f -> %.2f)",
            best_edits, base_score["composite"], best_score["composite"],
            base_score["delta_e"], best_score["delta_e"],
        )
    return best_svg, {
        "applied": applied,
        "edits": best_edits,
        "score_before": base_score["composite"],
        "score_after": best_score["composite"],
        "delta_e_before": base_score["delta_e"],
        "delta_e_after": best_score["delta_e"],
    }


def _namespace_svg_ids(svg_text, prefix):
    """Prefixes all id="...", url(#...), and href="#..." inside a patch SVG so it merges cleanly
    into a parent SVG without any ID collisions."""
    ids = set(re.findall(r'\bid="([^"]+)"', svg_text))
    if not ids:
        return svg_text
    for cid in sorted(ids, key=len, reverse=True):
        new_id = f"{prefix}{cid}"
        svg_text = svg_text.replace(f'id="{cid}"', f'id="{new_id}"')
        svg_text = svg_text.replace(f"url(#{cid})", f"url(#{new_id})")
        svg_text = svg_text.replace(f'href="#{cid}"', f'href="#{new_id}"')
    return svg_text


def _find_error_regions(err_map, max_patches=2, threshold=34.0):
    """Locates up to `max_patches` non-overlapping normalized boxes (x0, y0, x1, y1 in [0, 1])
    with the highest localized error."""
    h, w = err_map.shape
    # Sliding window of ~32% of the image to give the model full semantic context around the defect
    wh = max(48, int(h * 0.34))
    ww = max(48, int(w * 0.34))
    stride_y = max(16, wh // 4)
    stride_x = max(16, ww // 4)
    candidates = []
    for y in range(0, h - wh + 1, stride_y):
        for x in range(0, w - ww + 1, stride_x):
            score = float(err_map[y : y + wh, x : x + ww].mean())
            if score >= threshold:
                candidates.append((score, x, y, x + ww, y + wh))
    candidates.sort(key=lambda t: t[0], reverse=True)
    picked = []
    for score, x0, y0, x1, y1 in candidates:
        # Enforce low overlap (IoU < 0.2) with previously selected regions
        overlap = False
        for _, px0, py0, px1, py1 in picked:
            ix = max(0, min(x1, px1) - max(x0, px0))
            iy = max(0, min(y1, py1) - max(y0, py0))
            inter = ix * iy
            union = (x1 - x0) * (y1 - y0) + (px1 - px0) * (py1 - py0) - inter
            if inter / max(union, 1) > 0.2:
                overlap = True
                break
        if not overlap:
            picked.append((score, x0, y0, x1, y1))
            if len(picked) >= max_patches:
                break
    return [(x0 / w, y0 / h, x1 / w, y1 / h, score) for score, x0, y0, x1, y1 in picked]


def _composite_patch(parent_svg, patch_svg, box_norm, patch_idx):
    """Splices a cropped patch SVG into parent_svg at normalized box (nx0, ny0, nx1, ny1)
    inside a cleanly clipped <g> with namespaced IDs."""
    vx, vy, vw, vh = svg_viewbox(parent_svg)
    px, py, pw, ph = svg_viewbox(patch_svg)
    if pw <= 0 or ph <= 0:
        return None
    nx0, ny0, nx1, ny1 = box_norm
    tx = vx + nx0 * vw
    ty = vy + ny0 * vh
    tw = (nx1 - nx0) * vw
    th = (ny1 - ny0) * vh

    prefix = f"r{patch_idx}_"
    ns_patch = _namespace_svg_ids(patch_svg, prefix)
    # Extract inner body of patch <svg ...>...</svg>
    head = re.match(r"<svg\b[^>]*>", ns_patch)
    tail_idx = ns_patch.rfind("</svg>")
    if not head or tail_idx < 0:
        return None
    inner = ns_patch[head.end() : tail_idx]

    sx = tw / pw
    sy = th / ph
    mask_id = f"{prefix}mask"
    filt_id = f"{prefix}blur"
    # Soft Gaussian-feathered SVG mask so detail patches blend seamlessly without harsh rectangular seams
    feather = max(4.0, min(tw, th) * 0.06)
    inset = feather * 1.4
    rx = min(tw, th) * 0.08
    mask_def = (
        f'<defs>'
        f'<filter id="{filt_id}" x="-20%" y="-20%" width="140%" height="140%">'
        f'<feGaussianBlur stdDeviation="{feather:.2f}"/>'
        f'</filter>'
        f'<mask id="{mask_id}" maskUnits="userSpaceOnUse">'
        f'<rect x="{vx:.2f}" y="{vy:.2f}" width="{vw:.2f}" height="{vh:.2f}" fill="#000"/>'
        f'<rect x="{tx + inset:.2f}" y="{ty + inset:.2f}" width="{max(1.0, tw - 2 * inset):.2f}" '
        f'height="{max(1.0, th - 2 * inset):.2f}" rx="{rx:.2f}" ry="{rx:.2f}" fill="#fff" filter="url(#{filt_id})"/>'
        f'</mask></defs>'
    )
    patch_group = (
        f'\n{mask_def}\n'
        f'<g id="{prefix}detail_patch" mask="url(#{mask_id})">'
        f'<g transform="translate({tx - px * sx:.2f} {ty - py * sy:.2f}) scale({sx:.5f} {sy:.5f})">'
        f"{inner}"
        f"</g></g>\n"
    )
    end_idx = parent_svg.rfind("</svg>")
    if end_idx < 0:
        return None
    merged = parent_svg[:end_idx] + patch_group + parent_svg[end_idx:]
    return repair_svg(merged)


def complete_missing_regions(model, target_pil, svg_text, max_patches=2, error_threshold=34.0,
                             temperature=0.5, seed=0, max_new_tokens=12000, color_strength=0.85, use_lpips=True):
    """Detects high-error/unfinished regions in svg_text, vectorizes high-resolution crops of those
    regions (giving each missed region 1024 full vision tokens), and splices them ONLY when they
    strictly improve the global visual score."""
    if not svg_text or max_patches <= 0 or not is_valid(svg_text):
        return svg_text, {"patches_applied": 0}

    cur_svg = svg_text
    cur_score = score_svg(target_pil, cur_svg, eval_long_edge=384, use_lpips=use_lpips)
    err_map, _, _ = spatial_error_map(target_pil, cur_svg, long_edge=512)
    regions = _find_error_regions(err_map, max_patches=max_patches, threshold=error_threshold)
    if not regions:
        return cur_svg, {"patches_applied": 0, "score_before": cur_score["composite"], "score_after": cur_score["composite"]}

    w, h = target_pil.size
    applied = 0
    init_score = cur_score["composite"]
    for idx, (nx0, ny0, nx1, ny1, reg_err) in enumerate(regions):
        cx0, cy0 = max(0, int(round(nx0 * w))), max(0, int(round(ny0 * h)))
        cx1, cy1 = min(w, int(round(nx1 * w))), min(h, int(round(ny1 * h)))
        if cx1 - cx0 < 32 or cy1 - cy0 < 32:
            continue
        crop = target_pil.crop((cx0, cy0, cx1, cy1))
        raw, _ = generate_svg_text(
            model, crop, max_new_tokens=max_new_tokens, temperature=temperature, seed=seed + 77 * (idx + 1),
            loop_guard=True,
        )
        patch_svg, _ = extract_svg(raw, repair=True)
        if not patch_svg:
            continue
        patch_svg = crop_to_frame(patch_svg, padding_box(*crop.size))
        if color_strength > 0:
            patch_svg, _ = optimize_svg_colors(crop, patch_svg, strength=color_strength, use_lpips=use_lpips)
        merged = _composite_patch(cur_svg, patch_svg, (nx0, ny0, nx1, ny1), idx + 1)
        if not merged or not is_valid(merged):
            continue
        cand_score = score_svg(target_pil, merged, eval_long_edge=384, use_lpips=use_lpips)
        # Strict acceptance gate: must strictly improve overall visual quality!
        if cand_score["composite"] > cur_score["composite"] + 0.3:
            logging.info(
                "UnlimitedSVG region completion patch %d (err=%.1f): composite %.2f -> %.2f",
                idx + 1, reg_err, cur_score["composite"], cand_score["composite"],
            )
            cur_svg = merged
            cur_score = cand_score
            applied += 1
        else:
            logging.info(
                "UnlimitedSVG region completion patch %d rejected (%.2f -> %.2f)",
                idx + 1, cur_score["composite"], cand_score["composite"],
            )
    return cur_svg, {
        "patches_applied": applied,
        "regions_checked": len(regions),
        "score_before": init_score,
        "score_after": cur_score["composite"],
    }


def _group_id_map(root, groups):
    """Renders top-level semantic groups with unique flat 24-bit colors to locate each group's visible pixels."""
    clone = copy.deepcopy(root)
    # Identify target groups by their tree index among direct children of <svg>
    target_indices = {idx for idx, _ in groups}
    for ci, child in enumerate(list(clone)):
        lt = _local_tag(child.tag)
        if lt in _SKIP_CONTAINERS:
            continue
        if ci in target_indices:
            gid = ci + 1
            hex_id = f"#{gid:06x}"
            for el in child.iter():
                for attr in ("opacity", "fill-opacity", "stroke-opacity", "filter", "style"):
                    if attr in el.attrib:
                        del el.attrib[attr]
                if _local_tag(el.tag) in _DRAWABLE_TAGS:
                    el.set("shape-rendering", "crispEdges")
                    fill = (el.get("fill") or "").strip().lower()
                    stroke = (el.get("stroke") or "").strip().lower()
                    if fill == "none" and stroke and stroke != "none":
                        el.set("fill", "none")
                        el.set("stroke", hex_id)
                    else:
                        el.set("fill", hex_id)
                        el.set("stroke", "none")
        else:
            # Render non-target groups in black so occlusion stays accurate
            for el in child.iter():
                if _local_tag(el.tag) in _DRAWABLE_TAGS:
                    el.set("fill", "#000000")
                    el.set("stroke", "none")
    return ET.tostring(clone, encoding="unicode")


def _compose_transform(orig_tf, dx, dy, cx, cy, sx=1.0, sy=1.0):
    parts = []
    if abs(dx) > 1e-3 or abs(dy) > 1e-3:
        parts.append(f"translate({dx:.2f} {dy:.2f})")
    if abs(sx - 1.0) > 1e-3 or abs(sy - 1.0) > 1e-3:
        parts.append(f"translate({cx:.2f} {cy:.2f}) scale({sx:.4f} {sy:.4f}) translate({-cx:.2f} {-cy:.2f})")
    if orig_tf:
        parts.append(orig_tf.strip())
    return " ".join(parts)


def optimize_svg_geometry(target_pil, svg_text, strength=0.6, max_groups=8, eval_long_edge=320, use_lpips=True):
    """Coarse-to-fine coordinate-descent geometry snapping for the highest-error semantic groups.
    Optimizes small (dx, dy) translations and gentle (sx, sy) scaling around each group's centroid
    to snap drifted outlines onto target edges while keeping 100% clean editable vector SVG.
    Strictly gated by full-image visual score."""
    if not svg_text or strength <= 0.0 or not is_valid(svg_text):
        return svg_text, {"applied": False, "groups_moved": 0}
    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError:
        return svg_text, {"applied": False, "groups_moved": 0}

    vx, vy, vw, vh = svg_viewbox(svg_text)
    # Candidate semantic groups: direct children <g> of <svg> excluding background/ground-shadows
    skip_words = ("background", "bg", "wall", "floor", "sky", "shadow")
    groups = []
    for ci, child in enumerate(list(root)):
        if _local_tag(child.tag) != "g":
            continue
        gid_name = (child.get("id") or "").lower()
        if any(w in gid_name for w in skip_words):
            continue
        groups.append((ci, child))
    if not groups:
        return svg_text, {"applied": False, "groups_moved": 0}

    w, h = target_pil.size
    scale = eval_long_edge / max(w, h)
    ew, eh = max(64, round(w * scale)), max(64, round(h * scale))
    err_map, tgt_rgb, _ = spatial_error_map(target_pil, svg_text, long_edge=eval_long_edge)
    eh, ew = err_map.shape

    id_svg = _group_id_map(root, groups)
    id_rgb, ok = rasterize_rgb(id_svg, ew, eh, background="#000000")
    if not ok:
        return svg_text, {"applied": False, "groups_moved": 0}
    id_map = (
        (id_rgb[..., 0].astype(np.int32) << 16)
        | (id_rgb[..., 1].astype(np.int32) << 8)
        | id_rgb[..., 2].astype(np.int32)
    )

    # Rank groups by mean local error * sqrt(area) so we focus on visibly drifted foreground groups
    ranked = []
    for ci, child in groups:
        mask = id_map == (ci + 1)
        area = int(mask.sum())
        if area < 40 or area > int(0.65 * ew * eh):
            continue
        ys, xs = np.nonzero(mask)
        local_err = float(err_map[mask].mean())
        cx_svg = vx + (float(xs.mean()) / ew) * vw
        cy_svg = vy + (float(ys.mean()) / eh) * vh
        # Padded bounding box in eval pixels for fast local scoring
        pad_px = max(12, int(0.05 * max(ew, eh)))
        by0, by1 = max(0, int(ys.min()) - pad_px), min(eh, int(ys.max()) + pad_px)
        bx0, bx1 = max(0, int(xs.min()) - pad_px), min(ew, int(xs.max()) + pad_px)
        ranked.append((local_err * (area ** 0.25), ci, child, cx_svg, cy_svg, (bx0, by0, bx1, by1)))
    ranked.sort(key=lambda t: t[0], reverse=True)
    if not ranked:
        return svg_text, {"applied": False, "groups_moved": 0}

    tgt_f = tgt_rgb.astype(np.float32)
    # Precompute target Sobel magnitude for fast edge alignment inside each group's crop
    tgt_gray = (0.299 * tgt_f[..., 0] + 0.587 * tgt_f[..., 1] + 0.114 * tgt_f[..., 2]) / 255.0
    from .scoring import _sobel_mag
    tgt_edge = _sobel_mag(tgt_gray)

    def _local_loss(cand_svg, box):
        bx0, by0, bx1, by1 = box
        ren, rok = rasterize_rgb(cand_svg, ew, eh)
        if not rok:
            return 1e9
        rf = ren[by0:by1, bx0:bx1].astype(np.float32)
        tf = tgt_f[by0:by1, bx0:bx1]
        l1 = float(np.abs(rf - tf).mean())
        rg = (0.299 * rf[..., 0] + 0.587 * rf[..., 1] + 0.114 * rf[..., 2]) / 255.0
        re_mag = _sobel_mag(rg)
        te_mag = tgt_edge[by0:by1, bx0:bx1]
        edge_l1 = float(np.abs(re_mag - te_mag).mean()) * 40.0
        return l1 + edge_l1

    base_score = score_svg(target_pil, svg_text, eval_long_edge=384, use_lpips=use_lpips)
    max_shift = max(4.0, 12.0 * float(strength))
    steps = [max_shift, max_shift * 0.5, max_shift * 0.25]
    moved = 0

    for _, ci, child, cx_svg, cy_svg, box in ranked[:max_groups]:
        orig_tf = child.get("transform")
        cur_svg = ET.tostring(root, encoding="unicode")
        best_loss = _local_loss(cur_svg, box)
        start_loss = best_loss
        best_params = (0.0, 0.0, 1.0, 1.0)

        # Coarse-to-fine translation search
        dx, dy, sx, sy = 0.0, 0.0, 1.0, 1.0
        for stp in steps:
            improved = False
            for ddx, ddy in ((stp, 0), (-stp, 0), (0, stp), (0, -stp)):
                cand_dx, cand_dy = dx + ddx, dy + ddy
                child.set("transform", _compose_transform(orig_tf, cand_dx, cand_dy, cx_svg, cy_svg, sx, sy))
                loss = _local_loss(ET.tostring(root, encoding="unicode"), box)
                if loss < best_loss - 0.15:
                    best_loss = loss
                    best_params = (cand_dx, cand_dy, sx, sy)
                    improved = True
            if improved:
                dx, dy, sx, sy = best_params

        # Gentle isotropic/anisotropic scale polish (+/- 4%)
        for dsx, dsy in ((1.04, 1.04), (0.96, 0.96), (1.03, 1.0), (0.97, 1.0), (1.0, 1.03), (1.0, 0.97)):
            cand_sx, cand_sy = sx * dsx, sy * dsy
            child.set("transform", _compose_transform(orig_tf, dx, dy, cx_svg, cy_svg, cand_sx, cand_sy))
            loss = _local_loss(ET.tostring(root, encoding="unicode"), box)
            if loss < best_loss - 0.15:
                best_loss = loss
                best_params = (dx, dy, cand_sx, cand_sy)
        dx, dy, sx, sy = best_params

        if best_loss < start_loss * 0.985 and (abs(dx) > 0.1 or abs(dy) > 0.1 or abs(sx - 1.0) > 0.005 or abs(sy - 1.0) > 0.005):
            child.set("transform", _compose_transform(orig_tf, dx, dy, cx_svg, cy_svg, sx, sy))
            moved += 1
        else:
            if orig_tf is None:
                if "transform" in child.attrib:
                    del child.attrib["transform"]
            else:
                child.set("transform", orig_tf)

    if moved == 0:
        return svg_text, {"applied": False, "groups_moved": 0}
    cand_svg = ET.tostring(root, encoding="unicode")
    if not is_valid(cand_svg):
        return svg_text, {"applied": False, "groups_moved": 0}
    new_score = score_svg(target_pil, cand_svg, eval_long_edge=384, use_lpips=use_lpips)
    if new_score["composite"] > base_score["composite"] + 0.05:
        logging.info(
            "UnlimitedSVG geometry snap: %d groups adjusted, composite %.2f -> %.2f (edge %.3f -> %.3f)",
            moved, base_score["composite"], new_score["composite"], base_score["edge_sim"], new_score["edge_sim"],
        )
        return cand_svg, {
            "applied": True,
            "groups_moved": moved,
            "score_before": base_score["composite"],
            "score_after": new_score["composite"],
        }
    return svg_text, {"applied": False, "groups_moved": 0}


def closed_loop_visual_refine(model, target_pil, pass1_svg, temperature=0.35, seed=0,
                              max_new_tokens=6144, color_strength=0.8, use_lpips=True):
    """True closed-loop 2-pass visual-feedback refinement: renders `pass1_svg`, feeds BOTH
    [target_pil, pass1_render] into the multi-image decoder, and splices the generated native
    vector <g> layers directly before </svg> (zero masks, 100% editable paths). Strictly score-gated."""
    if not pass1_svg or not is_valid(pass1_svg):
        return pass1_svg, {"applied": False}

    base_score = score_svg(target_pil, pass1_svg, eval_long_edge=384, use_lpips=use_lpips)
    w, h = target_pil.size
    ren_rgb, ok = rasterize_rgb(pass1_svg, w, h)
    if not ok:
        return pass1_svg, {"applied": False}
    pass1_pil = Image.fromarray(ren_rgb, "RGB")

    raw, _ = generate_svg_refinement(
        model, target_pil, pass1_pil, max_new_tokens=max_new_tokens,
        temperature=temperature, seed=seed, loop_guard=True,
    )
    # Accept either a full <svg>...</svg> wrapper or direct <defs>/<g> fragment
    frag, _ = extract_svg(raw, repair=True)
    if frag:
        head = re.match(r"<svg\b[^>]*>", frag)
        tail = frag.rfind("</svg>")
        inner = frag[head.end() : tail] if (head and tail > 0) else ""
    else:
        g_start = raw.find("<defs")
        if g_start < 0:
            g_start = raw.find("<g")
        if g_start < 0:
            return pass1_svg, {"applied": False, "score_before": base_score["composite"], "score_after": base_score["composite"]}
        wrapped = repair_svg(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024">{raw[g_start:]}</svg>')
        head = re.match(r"<svg\b[^>]*>", wrapped)
        tail = wrapped.rfind("</svg>")
        inner = wrapped[head.end() : tail] if (head and tail > 0) else ""

    if not inner.strip():
        return pass1_svg, {"applied": False, "score_before": base_score["composite"], "score_after": base_score["composite"]}

    ns_inner = _namespace_svg_ids(inner, "cl_")
    end_idx = pass1_svg.rfind("</svg>")
    if end_idx < 0:
        return pass1_svg, {"applied": False}
    merged = repair_svg(pass1_svg[:end_idx] + f'\n<g id="cl_refinement">\n{ns_inner}\n</g>\n' + pass1_svg[end_idx:])
    if not is_valid(merged):
        return pass1_svg, {"applied": False, "score_before": base_score["composite"], "score_after": base_score["composite"]}

    if color_strength > 0:
        merged, _ = optimize_svg_colors(target_pil, merged, strength=color_strength, use_lpips=use_lpips)
    new_score = score_svg(target_pil, merged, eval_long_edge=384, use_lpips=use_lpips)
    if new_score["composite"] > base_score["composite"] + 0.15:
        logging.info(
            "UnlimitedSVG closed-loop refine: composite %.2f -> %.2f (worstP %.1f -> %.1f)",
            base_score["composite"], new_score["composite"], base_score["worst_patch_de"], new_score["worst_patch_de"],
        )
        return merged, {
            "applied": True,
            "score_before": base_score["composite"],
            "score_after": new_score["composite"],
        }
    return pass1_svg, {
        "applied": False,
        "score_before": base_score["composite"],
        "score_after": base_score["composite"],
        "candidate_score": new_score["composite"],
    }


