# FL UnlimitedSVG

Image-to-SVG vectorization for ComfyUI, powered by Baidu's [Unlimited-SVG](https://github.com/baidu/Unlimited-SVG). The model redraws any image (logos, icons, diagrams, illustrations, photos) as a structured, editable SVG: named groups, paths, gradients. It is built on DeepSeek-OCR: a SAM ViT-B + CLIP-L encoder compresses the image to 1,057 tokens, and a 3B mixture-of-experts language model (about 0.6B active per token) writes the SVG code.

This pack is a native port. The encoder and language model are reimplemented on ComfyUI's own torch ops, with a static KV cache and CUDA-graph decoding, so it needs no `transformers`, no `trust_remote_code` and no vLLM, and it writes SVG tokens about 6x faster than the reference Transformers pipeline.

[![Unlimited-SVG](https://img.shields.io/badge/Unlimited--SVG-GitHub-blue?style=for-the-badge&logo=github&logoColor=white)](https://github.com/baidu/Unlimited-SVG)
[![Weights](https://img.shields.io/badge/Unlimited--SVG-HuggingFace-yellow?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/baidu/Unlimited-SVG)
[![Patreon](https://img.shields.io/badge/Patreon-Support%20Me-F96854?style=for-the-badge&logo=patreon&logoColor=white)](https://www.patreon.com/Machinedelusions)

![Live vectorization in ComfyUI](assets/unlimited_svg_live.gif)

*Live vectorization in ComfyUI (real time, not sped up): the SVG drawing builds on the left while the code streams on the right, 8,242 tokens at ~760 tok/s on an RTX PRO 6000 (v1.1.0).*

![Unlimited-SVG: input, SVG, vector zoom](assets/unlimited_svg.gif)

![FL UnlimitedSVG node graph](assets/workflow.png)

## Features

- **Image to editable SVG**: any `IMAGE` in; batches are vectorized image by image
- **Live preview on the node**: watch the drawing build up (left) while the SVG code streams in (right), with token count and speed
- **Native ComfyUI `SVG` output**: works with core nodes such as **Save SVG**, plus a rasterized `IMAGE` preview and the raw SVG text
- **Fast decoding**: fused Triton kernels, static KV cache and CUDA graphs, about 700 to 890 tokens/s on an RTX PRO 6000 versus about 55 for the reference
- **Automatic model download**: the loader fetches the pinned checkpoint from Hugging Face on first run
- **Crop to image**: the model draws on a padded square canvas; the SVG is re-framed to your image's own aspect ratio (optional)
- **Transparency aware**: connect the Load Image `MASK` and transparent pixels are composited onto white, like upstream
- **Resolution-free rendering**: rasterize any SVG at up to 16K with resvg
- **ComfyUI memory management**: the model loads and offloads through ComfyUI's model manager; generation can be interrupted

## Nodes

| Node | Description |
|------|-------------|
| **FL UnlimitedSVG Model Loader** | Downloads (if needed) and loads Unlimited-SVG (plus optional LoRA adapters from `models/unlimited_svg/loras/`) |
| **FL UnlimitedSVG Vectorize** | Image to SVG with live preview, loop guard, live `<defs>` constraint, Best-of-N reranking, color/geometry polish, optional aspect tiling & region completion |
| **FL UnlimitedSVG Refine** | Standalone post-refinement node: XML/defs auto-repair, alpha-safe color & gradient stop polish, foreground group geometry snapping, closed-loop 2-pass refinement, and detail completion |
| **FL UnlimitedSVG Rasterize** | Renders `SVG` to an `IMAGE` at any size |
| **FL UnlimitedSVG Save SVG** | Writes plain `.svg` files to the output folder and previews them on the node |

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/filliptm/ComfyUI-FL-UnlimitedSVG.git
cd ComfyUI-FL-UnlimitedSVG
pip install -r requirements.txt
```

Or search for `ComfyUI-FL-UnlimitedSVG` in ComfyUI Manager.

## Models

On first execution, **FL UnlimitedSVG Model Loader** downloads [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) into `ComfyUI/models/unlimited_svg/Unlimited-SVG`:

| File | Size |
|------|------|
| `model-00001-of-000001.safetensors` | 6.7 GB |
| `tokenizer.json`, `config.json`, `LICENSE` | 10 MB |

Disable `download_if_missing` to require files you placed there yourself. The folder can also be set with an `unlimited_svg:` entry in `extra_model_paths.yaml`.

## Quick Start

1. Load the example workflow [`examples/unlimited_svg_vectorize.json`](examples/unlimited_svg_vectorize.json).
2. Pick an image in **Load Image**. For photos and paintings, set `temperature` to about 0.6.
3. Queue. The SVG lands in `output/UnlimitedSVG/`.

## Settings

- `temperature` (default 0): 0 is greedy decoding, the upstream default and the best choice for logos, icons, CAD drawings, diagrams and charts (upstream suggests 0 to 0.3). For photos and natural scenes upstream suggests 0.5 to 0.8.
- `seed`: only used when `temperature` is above 0.
- `max_new_tokens` (default 30000, as upstream): an upper bound. A logo takes about 2K tokens and a detailed illustration about 15K to 25K. If the limit is hit, the open tags are closed and the partial drawing is returned.
- `crop_to_image` (default on): the model always draws on a 1024 x 1024 canvas covering the image padded to a 2048 px square. On re-frames the `viewBox` to the original image area; off keeps the raw canvas exactly as written.
- `top_p`, `top_k`, `repetition_penalty`: sampling controls, off by default as upstream. A small `repetition_penalty` such as 1.02 can break the rare greedy loop on busy images, at the cost of slightly bent coordinates.
- `preview_size`: long edge of the rasterized preview `IMAGE` output.
- Live preview: the node panel updates about three times a second while tokens are written. The partial SVG is closed off so it renders; streaming costs no measurable speed. It shows in the browser tab that queued the run.
- `precision` (loader): `bf16` (6.7 GB) is the upstream precision; `fp32` (13.4 GB) rounds less, so greedy runs depend less on near-tied tokens, and is about 25% slower.
- `cuda_graphs` (loader): on by default; off only for debugging.
- `lora` / `lora_strength` (loader, optional): load a LoRA `.safetensors` adapter from `ComfyUI/models/unlimited_svg/loras/`. Merged into the weights at load time for zero runtime overhead.
- `candidates` (optional, default 1): Best-of-N visual reranking. Shares image encoding and prompt prefill KV cache across N rollouts and automatically selects the highest visual + completeness match (LPIPS/SSIM/edge/Lab + worst-patch completeness).
- `loop_guard` (optional, default on): detects repeating path/coordinate loops mid-generation and rolls back the KV cache with a localized recovery burst so drawings finish cleanly instead of looping to the token limit.
- `color_refine` (optional, default 0; 0.85 recommended): fast 24-bit ID-map color and gradient stop polish (preserves alpha-fade glows/shadows), strictly score-gated to never reduce visual fidelity.
- `geometry_snap` (optional, default 0; 0.6 recommended): coarse-to-fine translation & scale snapping on drifted foreground `<g>` groups, strictly score-gated.
- `detail_patches` (optional, default 0; 1-2 for complex scenes): error-guided region completion that re-vectorizes missed/high-error areas at full resolution and blends them via a Gaussian-feathered SVG mask, strictly score-gated.
- `aspect_tiling` (optional, default off): enables DeepSeek-OCR aspect-matched local vision tiles (`2x1`/`1x2`/`2x2` + global view) for use with tiling-aligned LoRAs.

## Performance

Measured on an RTX PRO 6000 Blackwell Max-Q (bf16, model loaded, warm), decoding a fixed number of tokens:

| Decode speed | Logo (2K tokens) | Painted house (16K tokens) |
|---|---|---|
| Reference Transformers pipeline | about 55 tok/s | slower |
| PyTorch path (v1.0.0, or no Triton) | 361 tok/s | 322 tok/s |
| Triton fast path (v1.1.0, default when Triton is installed) | 875-889 tok/s | 691-697 tok/s |

- The fast path uses fused Triton kernels for single-token decode: MoE experts read in place, fused RMSNorm/RoPE/KV-cache write/SiLU, autotuned GEMV, flash-decoding attention over the live length, several decode steps plus sampling per CUDA-graph replay, and a parallel graph branch for the shared experts. It keeps the original rounding points; only summation order changes.
- Triton is optional. Without it (or with `FL_USVG_DISABLE_TRITON=1`) the pack uses the PyTorch path. On Windows install `triton-windows` to get the fast path. bf16 needs an RTX 30 series or newer GPU.
- Encode + prefill take about 0.25 s per image. The first run captures CUDA graphs and autotunes the kernels (a few seconds once per session).
- Peak VRAM is about 10-11 GB in bf16 (6.7 GB of weights plus up to 2 GB of KV cache), about 20 GB in fp32.

## Accuracy

The port was checked against the upstream `infer_hf.py` pipeline on the same input. The SAM encoder, the CLIP encoder and the language model match the upstream modules bit for bit in the same PyTorch build, and incremental (graph) decoding matches a full forward pass exactly in fp32. In bf16, the language model's logits are rounded to bf16, so many next-token choices are exact ties; different PyTorch builds or kernels (including upstream's own code on different torch versions) can break those ties differently, and greedy outputs then diverge after a few hundred tokens while staying equivalent drawings.

## Changelog

- **v1.3.0**: standalone **FL UnlimitedSVG Refine** node, live `<defs>`-constrained KV-cache rollback decoding, alpha-fade glow/sparkle gradient protection, coarse-to-fine foreground group geometry snapping (`geometry_snap`), DeepSeek-OCR aspect-aware local vision tiling (`aspect_tiling`), and multi-image closed-loop 2-pass visual-feedback refinement (`closed_loop_pass`).
- **v1.2.0**: quality & completeness upgrade: live repetition loop-guard with KV-cache rollback, XML/tag balancer and missing `<defs>` reference auto-repair, shared-prefill Best-of-N visual reranking (`candidates`), fast 24-bit ID-map color/gradient stop polish (`color_refine`), Gaussian-feathered error-guided region completion (`detail_patches`), and zero-overhead load-time LoRA merging (`models/unlimited_svg/loras/`).
- **v1.1.0**: fast decode path with optional Triton kernels: 2.4x faster on short SVGs (logo 361 -> 875 tok/s warm) and 2.2x on long ones (16K-token house 322 -> 691 tok/s), same VRAM. Works under ComfyUI's default cudaMallocAsync allocator. Falls back to the v1.0.0 PyTorch path when Triton is missing (or with `FL_USVG_DISABLE_TRITON=1`).
- **v1.0.0**: first release: native ComfyUI port of Unlimited-SVG with CUDA-graph decoding, live SVG preview on the node, Rasterize and Save SVG nodes.

## Requirements

- NVIDIA GPU with bf16 support (RTX 30 series or newer), 12 GB VRAM recommended
- Python 3.10+
- `resvg-py` for rasterizing (installed by `requirements.txt`)

## Credits

- [Unlimited-SVG](https://github.com/baidu/Unlimited-SVG) by Baidu, built on [DeepSeek-OCR](https://github.com/deepseek-ai/DeepSeek-OCR)
- The encoder and language model in `modules/` are reimplemented from the upstream code; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)
- SVG rendering by [resvg](https://github.com/linebender/resvg)

## License

MIT, matching the upstream Unlimited-SVG code and weights (Copyright (c) 2026 Baidu). The weights are downloaded from Hugging Face and not redistributed here.
