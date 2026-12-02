"""Visual fidelity & completeness scoring for Unlimited-SVG candidates and refinement gates."""
import logging
import math
import re
from collections import Counter

import numpy as np
import torch
from PIL import Image

from .svg import is_valid, rasterize_rgb

_LPIPS_CACHE = {}


def _get_lpips(device):
    key = str(device)
    if key not in _LPIPS_CACHE:
        try:
            import lpips

            net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
            for p in net.parameters():
                p.requires_grad_(False)
            _LPIPS_CACHE[key] = net
        except Exception:
            logging.debug("UnlimitedSVG: lpips not available; scoring with Lab/SSIM/Edge only.")
            _LPIPS_CACHE[key] = None
    return _LPIPS_CACHE[key]


def _rgb_to_lab(rgb):
    """Fast vectorized sRGB uint8 -> CIE Lab float32 (OpenCV if available, else pure NumPy)."""
    try:
        import cv2

        return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    except ImportError:
        arr = rgb.astype(np.float32) / 255.0
        lin = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
        x = (lin[..., 0] * 0.4124564 + lin[..., 1] * 0.3575761 + lin[..., 2] * 0.1804375) / 0.95047
        y = lin[..., 0] * 0.2126729 + lin[..., 1] * 0.7151522 + lin[..., 2] * 0.0721750
        z = (lin[..., 0] * 0.0193339 + lin[..., 1] * 0.1191920 + lin[..., 2] * 0.9503041) / 1.08883
        f = lambda t: np.where(t > 0.008856, np.cbrt(np.maximum(t, 0.0)), 7.787 * t + 16.0 / 116.0)
        fx, fy, fz = f(x), f(y), f(z)
        L = (116.0 * fy - 16.0) * (255.0 / 100.0)
        a = 500.0 * (fx - fy) + 128.0
        b = 200.0 * (fy - fz) + 128.0
        return np.stack([L, a, b], axis=-1).astype(np.float32)


def _sobel_mag(gray):
    """Sobel gradient magnitude for float32 grayscale (H, W) in [0, 1]."""
    try:
        import cv2

        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        return np.hypot(gx, gy)
    except ImportError:
        gx = np.zeros_like(gray)
        gy = np.zeros_like(gray)
        gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
        gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
        return np.hypot(gx, gy)


def _ssim_simple(a, b):
    """SSIM on uint8 RGB arrays (uses skimage if available, else windowed NumPy)."""
    try:
        from skimage.metrics import structural_similarity

        return float(structural_similarity(a, b, channel_axis=2, data_range=255))
    except ImportError:
        af = a.astype(np.float32)
        bf = b.astype(np.float32)
        c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        mu_a, mu_b = af.mean(axis=(0, 1)), bf.mean(axis=(0, 1))
        var_a, var_b = af.var(axis=(0, 1)), bf.var(axis=(0, 1))
        cov = ((af - mu_a) * (bf - mu_b)).mean(axis=(0, 1))
        num = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
        den = (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
        return float((num / den).mean())


def audit_structure(svg_text):
    xml_ok = is_valid(svg_text) if svg_text else False
    ids = set(re.findall(r'\bid="([^"]+)"', svg_text))
    refs = set(re.findall(r"url\(#([^)\s\"']+)\)", svg_text)) | set(re.findall(r'href="#([^"]+)"', svg_text))
    missing = sorted(refs - ids)
    ends_ok = svg_text.rstrip().endswith("</svg>")
    lines = [l.strip() for l in svg_text.splitlines() if len(l.strip()) > 30]
    max_rep = Counter(lines).most_common(1)[0][1] if lines else 0
    return {
        "xml_ok": xml_ok,
        "ends_ok": ends_ok,
        "n_missing_refs": len(missing),
        "missing_refs": missing,
        "max_line_rep": max_rep,
    }


def score_svg(target_pil, svg_text, eval_long_edge=384, use_lpips=True, device=None):
    """Scores an SVG against target_pil. Higher composite score = better visual & completeness match."""
    w, h = target_pil.size
    scale = eval_long_edge / max(w, h)
    ew, eh = max(32, round(w * scale)), max(32, round(h * scale))
    tgt = np.asarray(target_pil.convert("RGB").resize((ew, eh), Image.Resampling.LANCZOS), dtype=np.uint8)
    ren, render_ok = rasterize_rgb(svg_text, ew, eh)

    tgt_lab = _rgb_to_lab(tgt)
    ren_lab = _rgb_to_lab(ren)
    de_map = np.sqrt(((tgt_lab - ren_lab) ** 2).sum(axis=-1))
    delta_e = float(de_map.mean())

    # 8x8 spatial worst-patch error specifically punishes unfinished/missing regions
    grid = 8
    ph, pw = max(1, eh // grid), max(1, ew // grid)
    patches = [
        float(de_map[r * ph : (r + 1) * ph, c * pw : (c + 1) * pw].mean())
        for r in range(grid)
        for c in range(grid)
    ]
    patches.sort(reverse=True)
    worst_patch_de = float(np.mean(patches[: max(1, len(patches) // 6)]))

    ssim_val = _ssim_simple(tgt, ren)
    tgt_gray = (0.299 * tgt[..., 0] + 0.587 * tgt[..., 1] + 0.114 * tgt[..., 2]).astype(np.float32) / 255.0
    ren_gray = (0.299 * ren[..., 0] + 0.587 * ren[..., 1] + 0.114 * ren[..., 2]).astype(np.float32) / 255.0
    et, er = _sobel_mag(tgt_gray), _sobel_mag(ren_gray)
    edge_sim = float((et * er).sum() / (np.linalg.norm(et) * np.linalg.norm(er) + 1e-8))

    lpips_val = None
    if use_lpips:
        dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        net = _get_lpips(dev)
        if net is not None:
            with torch.inference_mode():
                t1 = torch.from_numpy(tgt.copy()).permute(2, 0, 1).unsqueeze(0).float().to(dev) / 127.5 - 1.0
                t2 = torch.from_numpy(ren.copy()).permute(2, 0, 1).unsqueeze(0).float().to(dev) / 127.5 - 1.0
                lpips_val = float(net(t1, t2).item())

    struct = audit_structure(svg_text)
    if lpips_val is not None:
        composite = (
            40.0 * (1.0 - min(lpips_val, 1.0))
            + 25.0 * max(0.0, ssim_val)
            + 15.0 * edge_sim
            + 10.0 * max(0.0, 1.0 - delta_e / 50.0)
            + 10.0 * max(0.0, 1.0 - worst_patch_de / 80.0)
        )
    else:
        composite = (
            40.0 * max(0.0, ssim_val)
            + 25.0 * edge_sim
            + 20.0 * max(0.0, 1.0 - delta_e / 50.0)
            + 15.0 * max(0.0, 1.0 - worst_patch_de / 80.0)
        )
    if not render_ok or not struct["xml_ok"]:
        composite -= 40.0
    composite -= 3.0 * min(struct["n_missing_refs"], 5)
    if struct["max_line_rep"] >= 5:
        composite -= 8.0

    return {
        "composite": composite,
        "lpips": lpips_val,
        "ssim": ssim_val,
        "delta_e": delta_e,
        "worst_patch_de": worst_patch_de,
        "edge_sim": edge_sim,
        "render_ok": render_ok,
        **struct,
    }


def spatial_error_map(target_pil, svg_text, long_edge=512):
    """Returns (err_map (H,W) float32, tgt_rgb, ren_rgb) combining Lab color error and edge deficit."""
    w, h = target_pil.size
    scale = long_edge / max(w, h)
    ew, eh = max(32, round(w * scale)), max(32, round(h * scale))
    tgt = np.asarray(target_pil.convert("RGB").resize((ew, eh), Image.Resampling.LANCZOS), dtype=np.uint8)
    ren, _ = rasterize_rgb(svg_text, ew, eh)
    de = np.sqrt(((_rgb_to_lab(tgt) - _rgb_to_lab(ren)) ** 2).sum(axis=-1))
    tgt_gray = (0.299 * tgt[..., 0] + 0.587 * tgt[..., 1] + 0.114 * tgt[..., 2]).astype(np.float32) / 255.0
    ren_gray = (0.299 * ren[..., 0] + 0.587 * ren[..., 1] + 0.114 * ren[..., 2]).astype(np.float32) / 255.0
    edge_err = np.abs(_sobel_mag(tgt_gray) - _sobel_mag(ren_gray)) * 25.0
    return de + edge_err, tgt, ren
