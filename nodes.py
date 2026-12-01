import logging
import os
from io import BytesIO

import torch

import comfy.utils
import folder_paths
from comfy_api.latest import io, ui

from .modules import (
    PRECISIONS,
    crop_to_frame,
    ensure_model_files,
    extract_svg,
    generate_svg_text,
    is_valid,
    load_unlimited_svg,
    padding_box,
    rasterize,
    svg_size,
    to_pil,
)


UnlimitedSVGModelIO = io.Custom("UNLIMITED_SVG_MODEL")
LIVE_EVENT = "fl_unlimited_svg.live"


def _send_live(node_id, **payload):
    try:
        from server import PromptServer

        server = PromptServer.instance
        if server is not None and node_id is not None:
            server.send_sync(LIVE_EVENT, {"node": str(node_id), **payload}, server.client_id)
    except Exception:
        logging.debug("UnlimitedSVG live preview event could not be sent.", exc_info=True)
CATEGORY = "FL/UnlimitedSVG"


def _svg_texts(svg):
    texts = []
    for item in svg.data:
        item.seek(0)
        texts.append(item.read().decode("utf-8"))
    return texts


def _to_svg(texts):
    return io.SVG.Type([BytesIO(t.encode("utf-8")) for t in texts])


class FLUnlimitedSVGModelLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FLUnlimitedSVGModelLoader",
            display_name="FL UnlimitedSVG Model Loader",
            category=CATEGORY,
            description="Load Baidu Unlimited-SVG (DeepSeek-OCR based image-to-SVG model, 3B MoE, bf16) from models/unlimited_svg. Missing files download from Hugging Face only when this node executes.",
            search_aliases=["svg", "vectorize", "vector", "image to svg", "trace", "unlimited svg"],
            inputs=[
                io.Boolean.Input(
                    "download_if_missing",
                    default=True,
                    tooltip="Download Unlimited-SVG (6.7 GB) into models/unlimited_svg when it is missing.",
                ),
                io.Combo.Input(
                    "precision",
                    options=list(PRECISIONS),
                    default="bf16",
                    tooltip="bf16 (6.7 GB) is the upstream precision. fp32 (13.4 GB) rounds less, so greedy runs depend less on near-tied tokens; about 25% slower.",
                ),
                io.Boolean.Input(
                    "cuda_graphs",
                    default=True,
                    tooltip="Capture decode steps in CUDA graphs. Several times faster token generation; turn off only for debugging.",
                ),
            ],
            outputs=[UnlimitedSVGModelIO.Output("model")],
        )

    @classmethod
    def execute(cls, download_if_missing, precision, cuda_graphs):
        weights, tokenizer = ensure_model_files(download_if_missing)
        return io.NodeOutput(load_unlimited_svg(weights, tokenizer, precision, cuda_graphs))


class FLUnlimitedSVGVectorize(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FLUnlimitedSVGVectorize",
            display_name="FL UnlimitedSVG Vectorize",
            category=CATEGORY,
            description="Redraw an image as a structured, editable SVG (groups, paths, gradients). The image is padded to a 2048 px square; the model writes SVG code token by token, so time grows with drawing complexity. Batches are vectorized image by image.",
            search_aliases=["svg", "vectorize", "vector", "image to svg", "trace", "unlimited svg"],
            inputs=[
                UnlimitedSVGModelIO.Input("model"),
                io.Image.Input("images"),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True,
                             tooltip="Only used when temperature > 0."),
                io.Float.Input(
                    "temperature",
                    default=0.0,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    tooltip="0 = greedy, the upstream default and best for logos, icons, CAD, diagrams and charts (0-0.3). Upstream suggests 0.5-0.8 for photos and natural scenes.",
                ),
                io.Int.Input(
                    "max_new_tokens",
                    default=30000,
                    min=256,
                    max=31000,
                    step=256,
                    tooltip="Upper bound on generated tokens (upstream uses 30000). If it is hit the SVG is closed off and returned partial.",
                ),
                io.Boolean.Input(
                    "crop_to_image",
                    default=True,
                    tooltip="The model draws on the padded square. On: re-frame the SVG to the original image area (drops the padding bars). Off: keep the raw 1024 x 1024 canvas exactly as the model wrote it.",
                ),
                io.Float.Input("top_p", default=1.0, min=0.05, max=1.0, step=0.01, optional=True,
                               tooltip="Nucleus sampling when temperature > 0."),
                io.Int.Input("top_k", default=0, min=0, max=1000, optional=True,
                             tooltip="Top-k sampling when temperature > 0 (0 = off)."),
                io.Float.Input("repetition_penalty", default=1.0, min=1.0, max=2.0, step=0.01, optional=True,
                               tooltip="1.0 = off (upstream). Small values like 1.02 can break rare loops on busy images, but bend coordinates."),
                io.Int.Input("preview_size", default=1024, min=128, max=8192, step=64, optional=True,
                             tooltip="Long edge of the rasterised preview IMAGE output."),
                io.Mask.Input("mask", optional=True,
                              tooltip="Alpha from Load Image. Transparent pixels are composited onto white before vectorizing, like upstream."),
            ],
            outputs=[
                io.SVG.Output("svg"),
                io.Image.Output("preview"),
                io.String.Output("svg_text", is_output_list=False),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, model, images, seed, temperature, max_new_tokens, crop_to_image, top_p=1.0, top_k=0,
                repetition_penalty=1.0, preview_size=1024, mask=None):
        texts, previews = [], []
        node_id = cls.hidden.unique_id if cls.hidden is not None else None
        batch = images.shape[0]
        pbar = comfy.utils.ProgressBar(images.shape[0] * max_new_tokens)
        for i in range(images.shape[0]):
            m = None
            if mask is not None:
                m = mask[min(i, mask.shape[0] - 1)]
            pil = to_pil(images[i], m)
            done = i * max_new_tokens
            timings = {}
            _send_live(node_id, stage="start", index=i, batch=batch, aspect=pil.size[0] / pil.size[1])

            def stream(text, tokens, seconds, i=i, pil=pil):
                partial, _ = extract_svg(text)
                if partial and crop_to_image:
                    partial = crop_to_frame(partial, padding_box(*pil.size))
                _send_live(node_id, stage="stream", index=i, batch=batch, text=text, svg=partial, tokens=tokens,
                           tps=tokens / max(seconds, 1e-6))
            raw, _ = generate_svg_text(
                model, pil, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, top_k=top_k,
                repetition_penalty=repetition_penalty, seed=seed + i, timings=timings,
                progress=lambda step, total: pbar.update_absolute(done + step), stream=stream,
            )
            svg, complete = extract_svg(raw)
            if not complete:
                logging.warning("UnlimitedSVG: generation stopped before </svg> (%d tokens); returning a closed-off partial SVG.", timings["tokens"])
            if svg and crop_to_image:
                svg = crop_to_frame(svg, padding_box(*pil.size))
            if svg and not is_valid(svg):
                logging.warning("UnlimitedSVG: output is not well-formed XML; the raw text is passed through.")
            logging.info(
                "UnlimitedSVG: %d tokens, encode %.2fs, prefill %.2fs, decode %.2fs (%.0f tok/s)",
                timings["tokens"], timings["encode"], timings["prefill"], timings["decode"],
                timings["tokens"] / max(timings["decode"], 1e-6),
            )
            texts.append(svg)
            last = dict(index=i, batch=batch, svg=svg, text=svg or raw, tokens=timings["tokens"],
                        tps=timings["tokens"] / max(timings["decode"], 1e-6),
                        seconds=timings["encode"] + timings["prefill"] + timings["decode"], complete=complete)
            _send_live(node_id, stage="done", index=i, batch=batch, text=raw, svg=svg, tokens=timings["tokens"],
                       tps=timings["tokens"] / max(timings["decode"], 1e-6), seconds=timings["encode"] + timings["prefill"] + timings["decode"],
                       complete=complete)
            w, h = svg_size(svg) if svg else pil.size
            scale = preview_size / max(w, h)
            previews.append(rasterize(svg, max(1, round(w * scale)), max(1, round(h * scale))) if svg else torch.ones(round(h * scale), round(w * scale), 3))
            pbar.update_absolute((i + 1) * max_new_tokens)
        if any(p.shape != previews[0].shape for p in previews):
            target = previews[0].shape[:2]
            previews = [comfy.utils.common_upscale(p.movedim(-1, 0)[None], target[1], target[0], "lanczos", "disabled")[0].movedim(0, -1) for p in previews]
        return io.NodeOutput(_to_svg(texts), torch.stack(previews), "\n\n".join(texts), ui={"fl_unlimited_svg": [last]})


class FLUnlimitedSVGRasterize(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FLUnlimitedSVGRasterize",
            display_name="FL UnlimitedSVG Rasterize",
            category=CATEGORY,
            description="Render SVG to an IMAGE at any resolution with resvg. Vectors stay sharp at every size.",
            search_aliases=["svg to image", "render svg", "rasterize", "svg"],
            inputs=[
                io.SVG.Input("svg"),
                io.Int.Input("long_edge", default=2048, min=16, max=16384, step=16,
                             tooltip="Output size of the longer side; the SVG's aspect ratio is kept."),
                io.String.Input("background", default="#ffffff", tooltip="CSS colour painted behind the drawing."),
            ],
            outputs=[io.Image.Output("image")],
        )

    @classmethod
    def execute(cls, svg, long_edge, background):
        out = []
        for text in _svg_texts(svg):
            w, h = svg_size(text)
            s = long_edge / max(w, h)
            out.append(rasterize(text, max(1, round(w * s)), max(1, round(h * s)), background))
        if any(o.shape != out[0].shape for o in out):
            target = out[0].shape[:2]
            out = [comfy.utils.common_upscale(o.movedim(-1, 0)[None], target[1], target[0], "lanczos", "disabled")[0].movedim(0, -1) for o in out]
        return io.NodeOutput(torch.stack(out))


class FLUnlimitedSVGSave(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FLUnlimitedSVGSave",
            display_name="FL UnlimitedSVG Save SVG",
            category=CATEGORY,
            description="Save SVGs to the output folder as plain .svg files (no workflow metadata, so they open cleanly in Illustrator, Figma and Inkscape) and preview them on the node.",
            search_aliases=["save svg", "export svg", "vector"],
            inputs=[
                io.SVG.Input("svg"),
                io.String.Input("filename_prefix", default="UnlimitedSVG/svg"),
            ],
            outputs=[io.SVG.Output("svg"), io.String.Output("paths")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, svg, filename_prefix):
        folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, folder_paths.get_output_directory())
        results, paths = [], []
        for i, text in enumerate(_svg_texts(svg)):
            name = f"{filename.replace('%batch_num%', str(i))}_{counter:05}_.svg"
            path = os.path.join(folder, name)
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            results.append(ui.SavedResult(name, subfolder, io.FolderType.output))
            paths.append(path)
            counter += 1
        return io.NodeOutput(svg, "\n".join(paths), ui={"images": results})
