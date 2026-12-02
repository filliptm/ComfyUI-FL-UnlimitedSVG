import logging
import re
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from safetensors import safe_open
from safetensors.torch import load_file
from tokenizers import Tokenizer

import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.utils

from . import decoder as D
from . import kernels
from .encoder import ClipEncoder, Projector, SamEncoder, encode_image, encode_image_tiled

ops = comfy.ops.disable_weight_init

IMAGE_SIZE = 2048  # upstream: base_size = image_size = 2048, crop_mode False
PATCH = 16
DOWNSAMPLE = 4
IMAGE_TOKEN = 128815
BOS, EOS = 0, 1
PROMPT = "<image> SVG:"
PAD_GRAY = 127  # int(0.5 * 255), the processor mean
BUCKET = 1024  # KV-length granularity of the captured decode graphs
CHECK_EVERY = 32  # decode steps between EOS / interrupt / progress checks
MULTI = 8  # decode steps captured per graph replay on the fused path


class UnlimitedSVGInner(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = ops.Embedding(D.VOCAB, D.HIDDEN)
        self.layers = nn.ModuleList([D.DecoderLayer(i) for i in range(D.LAYERS)])
        self.norm = D.RMSNorm(D.HIDDEN)
        self.sam_model = SamEncoder()
        self.vision_model = ClipEncoder()
        self.projector = Projector()
        self.image_newline = nn.Parameter(torch.empty(D.HIDDEN))
        self.view_seperator = nn.Parameter(torch.empty(D.HIDDEN))


class UnlimitedSVGNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = UnlimitedSVGInner()
        self.lm_head = ops.Linear(D.HIDDEN, D.VOCAB, bias=False)


class UnlimitedSVGModel:
    def __init__(self, patcher, tokenizer, dtype, attention, use_cuda_graph):
        self.patcher = patcher
        self.tokenizer = tokenizer
        self.dtype = dtype
        self.exact = attention == "eager"
        self.use_cuda_graph = use_cuda_graph
        self.prompt_ids = None
        self._graphs = {}
        self._static = None
        self._graph_pool = None


PRECISIONS = {"bf16": torch.bfloat16, "fp32": torch.float32}


def triton_enabled(device=None):
    return kernels.enabled(device)


def apply_lora_to_state_dict(state_dict, lora_path, strength=1.0):
    """Merges a LoRA safetensors file (keys `<prefix>.lora_A` / `<prefix>.lora_B`) into an unfused
    Unlimited-SVG state_dict in fp32 so the fused Triton/CUDA-graph fast path runs with zero overhead."""
    if not lora_path or strength == 0.0:
        return state_dict
    with safe_open(str(lora_path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        lora_sd = {k: f.get_tensor(k) for k in f.keys()}
    default_alpha = float(meta.get("lora_alpha", 0.0))
    merged = 0
    prefixes = sorted({k[: -len(".lora_A")] for k in lora_sd if k.endswith(".lora_A")})
    for prefix in prefixes:
        w_key = f"{prefix}.weight"
        if w_key not in state_dict:
            logging.warning("UnlimitedSVG LoRA: skipping unknown target %s", w_key)
            continue
        A = lora_sd[f"{prefix}.lora_A"].float()
        B = lora_sd[f"{prefix}.lora_B"].float()
        r = A.shape[0]
        alpha = float(lora_sd[f"{prefix}.alpha"].item()) if f"{prefix}.alpha" in lora_sd else (default_alpha or float(r))
        scale = (alpha / r) * float(strength)
        w = state_dict[w_key]
        state_dict[w_key] = (w.float() + scale * (B @ A)).to(w.dtype)
        merged += 1
    logging.info("UnlimitedSVG: merged LoRA %s (%d modules, strength=%.2f)", lora_path, merged, strength)
    return state_dict


def load_unlimited_svg(weights_path, tokenizer_path, precision="bf16", use_cuda_graph=True, attention="eager",
                       lora_path=None, lora_strength=1.0):
    """attention: "eager" is the upstream math (and the fastest decode with CUDA graphs); "sdpa" uses PyTorch SDPA."""
    dtype = PRECISIONS[precision]
    offload = comfy.model_management.unet_offload_device()
    raw_sd = load_file(str(weights_path))
    if lora_path:
        raw_sd = apply_lora_to_state_dict(raw_sd, lora_path, strength=lora_strength)
    state_dict = D.fuse_projections(D.stack_expert_weights(raw_sd))
    del raw_sd
    state_dict = {k: v.to(dtype) for k, v in state_dict.items()}
    with torch.device("meta"):
        net = UnlimitedSVGNet()
    net.load_state_dict(state_dict, strict=True, assign=True)
    net = net.to(offload).eval().requires_grad_(False)
    del state_dict
    patcher = comfy.model_patcher.ModelPatcher(
        net, load_device=comfy.model_management.get_torch_device(), offload_device=offload
    )
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    return UnlimitedSVGModel(patcher, tokenizer, dtype, attention, use_cuda_graph)


# ---------------------------------------------------------------- preprocessing


def to_pil(image, mask=None):
    """ComfyUI IMAGE (H, W, C) in [0, 1] -> RGB PIL, compositing transparency onto white like upstream.
    mask follows ComfyUI's LoadImage convention (1 = transparent)."""
    rgb = np.clip(255.0 * image[..., :3].cpu().float().numpy(), 0, 255).astype(np.uint8)
    pil = Image.fromarray(rgb, "RGB")
    if mask is not None:
        alpha = 1.0 - mask.cpu().float().numpy()
        if alpha.shape != rgb.shape[:2]:
            alpha = np.array(Image.fromarray((alpha * 255).astype(np.uint8)).resize(pil.size, Image.Resampling.BILINEAR)) / 255.0
        if (alpha < 1.0).any():
            rgba = pil.convert("RGBA")
            rgba.putalpha(Image.fromarray(np.clip(alpha * 255.0, 0, 255).astype(np.uint8), "L"))
            white = Image.new("RGB", pil.size, (255, 255, 255))
            white.paste(rgba, mask=rgba.getchannel("A"))
            pil = white
    return pil


def prepare_pixels(pil, dtype=torch.bfloat16):
    padded = ImageOps.pad(pil, (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.BICUBIC, color=(PAD_GRAY,) * 3)
    x = torch.from_numpy(np.asarray(padded, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return ((x - 0.5) / 0.5).to(dtype).unsqueeze(0)


def padding_box(width, height):
    """Where the image sits inside the 2048 x 2048 padded square (left, top, w, h), as ImageOps.pad places it."""
    if width > height:
        w, h = IMAGE_SIZE, round(height / width * IMAGE_SIZE)
    elif height > width:
        w, h = round(width / height * IMAGE_SIZE), IMAGE_SIZE
    else:
        w = h = IMAGE_SIZE
    return round((IMAGE_SIZE - w) * 0.5), round((IMAGE_SIZE - h) * 0.5), w, h


def choose_tile_grid(width, height):
    """Selects aspect-matched local tiling grid (w_crops, h_crops) to eliminate gray-bar waste on
    non-square images (2x1 for wide, 1x2 for tall, 2x2 for large near-square)."""
    ratio = width / max(height, 1)
    if ratio >= 1.35:
        return (2, 1)
    if ratio <= 1.0 / 1.35:
        return (1, 2)
    return (2, 2)


def prepare_local_tiles(pil, crop_ratio, tile_size=1024, dtype=torch.bfloat16):
    """Splits `pil` cleanly into (w_crops * h_crops, 3, tile_size, tile_size) normalized tensors with zero padding bars."""
    w_crops, h_crops = crop_ratio
    if w_crops == 1 and h_crops == 1:
        return None
    resized = pil.resize((w_crops * tile_size, h_crops * tile_size), Image.Resampling.BICUBIC)
    tiles = []
    for r in range(h_crops):
        for c in range(w_crops):
            crop = resized.crop((c * tile_size, r * tile_size, (c + 1) * tile_size, (r + 1) * tile_size))
            x = torch.from_numpy(np.asarray(crop, dtype=np.float32) / 255.0).permute(2, 0, 1)
            tiles.append(((x - 0.5) / 0.5).to(dtype))
    return torch.stack(tiles, dim=0)


def build_prompt(tokenizer, crop_ratio=(1, 1), tile_size=1024):
    before, after = PROMPT.split("<image>")
    q_g = IMAGE_SIZE // PATCH // DOWNSAMPLE
    image = ([IMAGE_TOKEN] * q_g + [IMAGE_TOKEN]) * q_g + [IMAGE_TOKEN]
    w_crops, h_crops = crop_ratio
    if w_crops > 1 or h_crops > 1:
        q_l = tile_size // PATCH // DOWNSAMPLE
        local = ([IMAGE_TOKEN] * (q_l * w_crops) + [IMAGE_TOKEN]) * (q_l * h_crops)
        image = local + image
    ids = [BOS] + tokenizer.encode(before, add_special_tokens=False).ids + image + tokenizer.encode(after, add_special_tokens=False).ids
    return ids


def build_multi_image_prompt(tokenizer, prompt_template="<image>\n<image>\nRefine SVG:"):
    """Builds token IDs for a multi-image prompt (e.g. target image + rendered Pass-1 SVG for closed-loop refinement)."""
    parts = prompt_template.split("<image>")
    q_g = IMAGE_SIZE // PATCH // DOWNSAMPLE
    one_img = ([IMAGE_TOKEN] * q_g + [IMAGE_TOKEN]) * q_g + [IMAGE_TOKEN]
    ids = [BOS]
    for i, part in enumerate(parts):
        if part:
            ids.extend(tokenizer.encode(part, add_special_tokens=False).ids)
        if i + 1 < len(parts):
            ids.extend(one_img)
    return ids


# ---------------------------------------------------------------- generation


def _forward(net, x, cos, sin, caches, write_at, kv_len, mask, exact):
    for layer, cache in zip(net.model.layers, caches):
        x = layer(x, cos, sin, cache, write_at, kv_len, mask, exact)
    return net.lm_head(net.model.norm(x[:, -1:]))[:, 0].float()


class _Static:
    """Static buffers for graph-captured decode steps."""

    def __init__(self, max_len, device, dtype):
        self.max_len = max_len
        self.caches = [
            (torch.zeros(1, D.HEADS, max_len, D.HEAD_DIM, device=device, dtype=dtype),
             torch.zeros(1, D.HEADS, max_len, D.HEAD_DIM, device=device, dtype=dtype))
            for _ in range(D.LAYERS)
        ]
        self.token = torch.zeros(1, 1, dtype=torch.long, device=device)
        self.pos = torch.zeros(1, dtype=torch.long, device=device)
        self.logits = torch.zeros(1, D.VOCAB, dtype=torch.float32, device=device)
        self.positions = torch.arange(max_len, device=device)
        self.cos_all, self.sin_all = D.rope_tables(self.positions, device, dtype)
        # multi-step replay state: token buffer, step counter, temperature and Gumbel noise
        self.out = torch.zeros(max_len, dtype=torch.long, device=device)
        self.step = torch.zeros(1, dtype=torch.long, device=device)
        self.temp = torch.ones(1, dtype=torch.float32, device=device)
        self.noise = torch.zeros(MULTI, D.VOCAB, dtype=torch.float32, device=device)
        self.ws = D.make_workspace(device) if device.type == "cuda" else None


def _weights_on(model, device):
    """True when every decoder weight is a plain tensor on device. Memory managers that stream or lazily cast
    weights (e.g. ComfyUI dynamic VRAM) can leave some on the CPU; the fused kernels need raw device pointers."""
    net = model.patcher.model
    key = (str(device), id(net))
    if getattr(model, "_weights_checked", None) != key:
        bad = [n for n, p in net.named_parameters()
               if not n.startswith(("model.sam_model", "model.vision_model", "model.projector")) and p.device != device]
        model._weights_ok = not bad
        model._weights_checked = key
        if bad:
            logging.warning("UnlimitedSVG: %d weights are not on %s (e.g. %s); using the PyTorch decode path.", len(bad), device, ", ".join(bad[:4]))
    return model._weights_ok


def _fast_ok(model, st):
    return (kernels.FUSED_ENABLED and model.dtype == torch.bfloat16 and st.token.device.type == "cuda"
            and kernels.enabled(st.token.device) and _weights_on(model, st.token.device)
            and (kernels.FLASH_ENABLED or torch.cuda.get_allocator_backend() != "cudaMallocAsync"))


def _decode_body_fast(model, st, kv_len):
    net = model.patcher.model
    layers = net.model.layers
    ws = st.ws
    torch.index_select(net.model.embed_tokens.weight, 0, st.token.view(-1), out=ws.x.view(1, -1))
    if kernels.FLASH_ENABLED:
        mask = None  # the flash-decoding kernel reads the position itself
    elif model.exact:
        valid = st.positions[:kv_len] <= st.pos
        mask = torch.zeros(1, kv_len, dtype=ws.x.dtype, device=ws.x.device).masked_fill_(~valid[None], torch.finfo(ws.x.dtype).min)
    else:
        mask = (st.positions[:kv_len] <= st.pos)[None]
    kernels.add_rmsnorm(ws.x, None, layers[0].input_layernorm.weight, D.RMS_EPS, ws.x, ws.h)
    for i, (layer, cache) in enumerate(zip(layers, st.caches)):
        nxt = layers[i + 1].input_layernorm if i + 1 < len(layers) else net.model.norm
        D.decode_layer_fast(layer, ws, st.cos_all, st.sin_all, st.pos, cache, kv_len, mask, model.exact, nxt)
    st.logits.copy_(F.linear(ws.h, net.lm_head.weight).float()[None])


def _decode_body(model, st, kv_len):
    if _fast_ok(model, st):
        return _decode_body_fast(model, st, kv_len)
    net = model.patcher.model
    x = net.model.embed_tokens(st.token)
    cos, sin = st.cos_all.index_select(0, st.pos), st.sin_all.index_select(0, st.pos)
    valid = st.positions[:kv_len] <= st.pos
    if model.exact:
        mask = torch.zeros(1, kv_len, dtype=x.dtype, device=x.device).masked_fill_(~valid[None], torch.finfo(x.dtype).min)
    else:
        mask = valid[None]
    st.logits.copy_(_forward(net, x, cos, sin, st.caches, st.pos, kv_len, mask, model.exact))


def _replay(model, st, key, body):
    """Runs body() through a CUDA graph cached under key (captured on first use)."""
    graph = model._graphs.get(key)
    if graph is None:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        mutable = [t for kv in st.caches for t in kv] + [st.pos, st.token, st.step, st.out, st.logits]
        saved = [t.clone() for t in mutable]  # warm-up writes must not leak
        with torch.cuda.stream(stream):
            for _ in range(2):
                body()
                for t, t0 in zip(mutable, saved):
                    t.copy_(t0)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=model._graph_pool):
            body()
        for t, t0 in zip(mutable, saved):
            t.copy_(t0)
        del saved
        model._graphs[key] = graph
    graph.replay()


def _decode_step(model, st, kv_len):
    if not model.use_cuda_graph or st.token.device.type != "cuda":
        _decode_body(model, st, kv_len)
        return
    _replay(model, st, kv_len, lambda: _decode_body(model, st, kv_len))


def _multi_body(model, st, greedy):
    """MULTI fused decode steps with sampling on the GPU: greedy argmax or Gumbel-max at temperature st.temp
    (same distribution as softmax sampling). Appends to st.out at st.step and advances token/pos/step."""
    for j in range(MULTI):
        _decode_body_fast(model, st, st.max_len)
        logits = st.logits if greedy else st.logits / st.temp + st.noise[j:j + 1]
        tok = logits.argmax(dim=-1)
        st.out.index_copy_(0, st.step, tok)
        st.token.copy_(tok.view(1, 1))
        st.pos.add_(1)
        st.step.add_(1)


class _Sampler:
    def __init__(self, temperature, top_p, top_k, repetition_penalty, seed, prompt_ids, device):
        self.greedy = temperature <= 0
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.penalty = repetition_penalty
        self.generator = torch.Generator(device=device).manual_seed(seed & 0xFFFFFFFFFFFFFFFF)
        self.seen = None
        if repetition_penalty != 1.0:
            self.seen = torch.zeros(D.VOCAB, dtype=torch.bool, device=device)
            self.seen[torch.tensor(prompt_ids, device=device)] = True

    def __call__(self, logits, extra_penalize=None, extra_penalty=1.0, temp_override=None):
        if self.seen is not None:
            penalised = torch.where(logits < 0, logits * self.penalty, logits / self.penalty)
            logits = torch.where(self.seen[None], penalised, logits)
        if extra_penalize is not None and extra_penalty > 1.0:
            penalised = torch.where(logits < 0, logits * extra_penalty, logits / extra_penalty)
            logits = torch.where(extra_penalize[None], penalised, logits)
        temp = self.temperature if temp_override is None else temp_override
        if temp <= 0:
            token = logits.argmax(dim=-1)
        else:
            logits = logits / temp
            if self.top_k > 0:
                kth = torch.topk(logits, min(self.top_k, logits.shape[-1]), dim=-1).values[..., -1:]
                logits = logits.masked_fill(logits < kth, -float("inf"))
            if self.top_p < 1.0:
                sorted_logits, order = torch.sort(logits, descending=False, dim=-1)
                cum = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
                remove = cum <= (1 - self.top_p)
                remove[..., -1:] = False
                logits = logits.masked_fill(remove.scatter(1, order, remove), -float("inf"))
            token = torch.multinomial(logits.softmax(dim=-1), 1, generator=self.generator)[:, 0]
        if self.seen is not None:
            self.seen[token] = True
        return token


_DEF_ID_EXTRACT_RE = re.compile(r'\bid="([^"]+)"')
_LIVE_REF_RE = re.compile(r'(url\(#|href="#)([^)"\'\s]+)([)"\'])')


def _find_invalid_ref_rollback(tokenizer, host_tokens, defined_ids, checked_chars):
    """Scans newly decoded SVG text after </defs> for an undefined url(#id) or href="#id" reference.
    If found, returns (rollback_token_index, prefix_str, closing_char, new_checked_chars) so the decoder
    can roll back the KV cache right after `url(#` / `href="#` and pick the highest-probability valid ID."""
    if not defined_ids:
        return None, checked_chars
    text = tokenizer.decode(host_tokens, skip_special_tokens=False)
    defs_end = text.find("</defs>")
    if defs_end < 0:
        return None, checked_chars
    scan_start = max(defs_end + 7, checked_chars)
    tail = text[scan_start:]
    for m in _LIVE_REF_RE.finditer(tail):
        prefix, ref_id, closer = m.group(1), m.group(2), m.group(3)
        if ref_id not in defined_ids:
            abs_char = scan_start + m.start() + len(prefix)
            # Find the exact token boundary ending right at or just before abs_char
            prefix_text = text[:abs_char]
            prefix_toks = tokenizer.encode(prefix_text, add_special_tokens=False).ids
            # Match prefix_toks against host_tokens (stay within safe rollback window <= 256 tokens)
            rb_step = len(prefix_toks)
            if 1 <= rb_step < len(host_tokens) and len(host_tokens) - rb_step <= 256:
                return (rb_step, prefix, closer, ref_id), abs_char
    return None, max(scan_start, len(text) - 24)


def _select_best_valid_id(model, st, out, n_prompt, rb_step, valid_ids, closer, fast_attn, tokenizer):
    """Scores every valid <defs> id using the model's live logits from rb_step (evaluating first token log-prob
    then greedily rolling through the winning ID's exact tokens) so the KV cache stays 100% consistent."""
    # Evaluate logits at rb_step (predicting the first token of the ID)
    pos = n_prompt + rb_step - 1
    st.token.copy_(out[rb_step - 1].view(1, 1))
    st.pos.fill_(pos)
    kv_len = st.max_len if fast_attn else min(st.max_len, -(-(pos + 1) // BUCKET) * BUCKET)
    _decode_step(model, st, kv_len)
    logp0 = F.log_softmax(st.logits[0], dim=-1)

    best_id, best_score, best_toks = None, -1e9, None
    for cid in valid_ids:
        toks = tokenizer.encode(cid + closer, add_special_tokens=False).ids
        if not toks:
            continue
        sc = float(logp0[toks[0]].item())
        if sc > best_score:
            best_score = sc
            best_id = cid
            best_toks = toks
    return best_id, best_toks


def _detect_token_loop(tokens, min_period=10, max_period=160, min_repeats=3):
    """Detects degenerate repeating token spans at the tail of `tokens` (e.g. repeated <path> or
    runaway coordinate loops). Returns (period, rollback_len) or None."""
    n = len(tokens)
    if n < min_period * min_repeats:
        return None
    max_p = min(max_period, n // min_repeats)
    # Check exact repeating periods ending at the tail
    for p in range(min_period, max_p + 1):
        tail = tokens[n - p :]
        reps = 1
        pos = n - 2 * p
        while pos >= 0 and tokens[pos : pos + p] == tail:
            reps += 1
            pos -= p
        if reps >= min_repeats:
            # Roll back to keep only 1 copy of the repeating block
            return p, (reps - 1) * p
    # Also catch near-identical coordinate-counting loops: same 8-token prefix repeating 4+ times in last 480 tokens
    win = tokens[max(0, n - 480) :]
    if len(win) >= 160:
        counts = {}
        for i in range(0, len(win) - 10, 4):
            ng = tuple(win[i : i + 10])
            counts[ng] = counts.get(ng, 0) + 1
        top_ng, top_cnt = max(counts.items(), key=lambda kv: kv[1])
        if top_cnt >= 5:
            # Find the 2nd occurrence from the start of the window and roll back there
            hits = [i for i in range(len(win) - 10) if tuple(win[i : i + 10]) == top_ng]
            if len(hits) >= 4:
                cut = len(win) - hits[1]
                if 16 <= cut <= 440:
                    return max(16, hits[1] - hits[0]), cut
    return None


def _prefill_image(model, pil, max_new_tokens, crop_mode=False, tile_size=1024):
    """Encodes `pil` (optionally with aspect-aware local tiling), allocates/resets static buffers, runs prefill,
    and returns (st, prompt_ids, n_prompt, max_new_tokens, first_logits, t_encode, t_prefill)."""
    comfy.model_management.load_models_gpu([model.patcher], force_full_load=True)
    net = model.patcher.model
    device = model.patcher.load_device
    dtype = model.dtype
    crop_ratio = choose_tile_grid(*pil.size) if crop_mode else (1, 1)
    if crop_ratio == (1, 1):
        if model.prompt_ids is None:
            model.prompt_ids = build_prompt(model.tokenizer)
        prompt = model.prompt_ids
    else:
        prompt = build_prompt(model.tokenizer, crop_ratio=crop_ratio, tile_size=tile_size)
    n_prompt = len(prompt)
    max_new_tokens = max(1, min(max_new_tokens, D.MAX_POSITIONS - n_prompt))
    max_len = min(D.MAX_POSITIONS, -(-(n_prompt + max_new_tokens) // BUCKET) * BUCKET)

    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    sync()
    t0 = time.perf_counter()
    pixels = prepare_pixels(pil, dtype=dtype).to(device)
    local_tiles = prepare_local_tiles(pil, crop_ratio, tile_size=tile_size, dtype=dtype)
    if local_tiles is not None:
        local_tiles = local_tiles.to(device)
    autocast = torch.autocast("cuda", dtype=dtype) if device.type == "cuda" else nullcontext()
    with autocast:
        if local_tiles is not None:
            features = encode_image_tiled(net.model, pixels, local_tiles, crop_ratio).to(dtype)
        else:
            features = encode_image(net.model, pixels).to(dtype)
    ids = torch.tensor(prompt, device=device)
    embeds = net.model.embed_tokens(ids).clone()
    embeds[ids == IMAGE_TOKEN] = features
    sync()
    t1 = time.perf_counter()

    st = model._static
    if st is None or st.max_len < max_len or st.token.device != device:
        model._graphs.clear()
        model._static = None
        st = model._static = _Static(max_len, device, dtype)
        model._graph_pool = torch.cuda.graph_pool_handle() if device.type == "cuda" else None
    for k, v in st.caches:
        k.zero_()
        v.zero_()
    positions = torch.arange(n_prompt, device=device)
    cos, sin = st.cos_all[:n_prompt], st.sin_all[:n_prompt]
    if model.exact:
        causal = torch.full((n_prompt, n_prompt), torch.finfo(dtype).min, device=device, dtype=dtype).triu_(1)
        logits = _forward(net, embeds[None], cos, sin, st.caches, positions, n_prompt, causal, True)
    else:
        logits = _forward_prefill_sdpa(net, embeds[None], cos, sin, st.caches, positions, n_prompt)
    sync()
    t2 = time.perf_counter()
    return st, prompt, n_prompt, max_new_tokens, logits, t1 - t0, t2 - t1


def _prefill_multi_images(model, pils, prompt_template, max_new_tokens):
    """Encodes multiple images (e.g. [target_pil, pass1_render_pil]) into a single prompt for closed-loop refinement."""
    comfy.model_management.load_models_gpu([model.patcher], force_full_load=True)
    net = model.patcher.model
    device = model.patcher.load_device
    dtype = model.dtype
    prompt = build_multi_image_prompt(model.tokenizer, prompt_template)
    n_prompt = len(prompt)
    max_new_tokens = max(1, min(max_new_tokens, D.MAX_POSITIONS - n_prompt))
    max_len = min(D.MAX_POSITIONS, -(-(n_prompt + max_new_tokens) // BUCKET) * BUCKET)

    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    sync()
    t0 = time.perf_counter()
    autocast = torch.autocast("cuda", dtype=dtype) if device.type == "cuda" else nullcontext()
    feats = []
    with autocast:
        for pil in pils:
            pixels = prepare_pixels(pil, dtype=dtype).to(device)
            feats.append(encode_image(net.model, pixels).to(dtype))
    all_feats = torch.cat(feats, dim=0)
    ids = torch.tensor(prompt, device=device)
    embeds = net.model.embed_tokens(ids).clone()
    embeds[ids == IMAGE_TOKEN] = all_feats
    sync()
    t1 = time.perf_counter()

    st = model._static
    if st is None or st.max_len < max_len or st.token.device != device:
        model._graphs.clear()
        model._static = None
        st = model._static = _Static(max_len, device, dtype)
        model._graph_pool = torch.cuda.graph_pool_handle() if device.type == "cuda" else None
    for k, v in st.caches:
        k.zero_()
        v.zero_()
    positions = torch.arange(n_prompt, device=device)
    cos, sin = st.cos_all[:n_prompt], st.sin_all[:n_prompt]
    if model.exact:
        causal = torch.full((n_prompt, n_prompt), torch.finfo(dtype).min, device=device, dtype=dtype).triu_(1)
        logits = _forward(net, embeds[None], cos, sin, st.caches, positions, n_prompt, causal, True)
    else:
        logits = _forward_prefill_sdpa(net, embeds[None], cos, sin, st.caches, positions, n_prompt)
    sync()
    t2 = time.perf_counter()
    return st, prompt, n_prompt, max_new_tokens, logits, t1 - t0, t2 - t1


def _decode_from_prefill(model, st, prompt, n_prompt, max_new_tokens, first_logits, temperature=0.0, top_p=1.0, top_k=0,
                         repetition_penalty=1.0, seed=0, loop_guard=True, defs_guard=True,
                         progress=None, stream=None, stream_interval=0.3):
    """Decodes one SVG rollout from an already-populated prompt KV cache. Returns (raw_text, tokens, decode_seconds, hit_eos, loop_breaks)."""
    device = model.patcher.load_device
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    t2 = time.perf_counter()

    sampler = _Sampler(temperature, top_p, top_k, repetition_penalty, seed, prompt, device)
    fast_attn = _fast_ok(model, st) and kernels.FLASH_ENABLED
    multi = (fast_attn and kernels.MULTISTEP_ENABLED and model.use_cuda_graph and type(sampler) is _Sampler
             and sampler.seen is None and top_k <= 0 and top_p >= 1.0)
    out = st.out[:max_new_tokens] if multi else torch.zeros(max_new_tokens, dtype=torch.long, device=device)
    token = sampler(first_logits)
    out[0] = token[0]

    produced = max_new_tokens
    done = False
    step = 1
    host_tokens = [int(out[0].item())]
    streamed_n, last_stream = 0, 0.0
    loop_breaks = 0
    max_loop_breaks = 6
    last_loop_check = 0
    # Live <defs>-constrained decoding state (zero overhead until </defs> is closed)
    defined_ids = None
    defs_checked_chars = 0
    defs_fixes = 0
    max_defs_fixes = 12
    last_defs_check = 0

    if multi:
        st.temp.fill_(max(temperature, 1e-6))
        key = ("multi", sampler.greedy)

    while step < max_new_tokens and not done:
        chunk_end = min(max_new_tokens, step + CHECK_EVERY)
        s = step
        if multi and s + MULTI <= chunk_end:
            st.token.copy_(out[s - 1].view(1, 1))
            st.pos.fill_(n_prompt + s - 1)
            st.step.fill_(s)
            while s + MULTI <= chunk_end:
                if not sampler.greedy:
                    u = torch.rand(MULTI, D.VOCAB, device=device, generator=sampler.generator)
                    st.noise.copy_(-torch.log(-torch.log(u.clamp_(1e-20, 1.0 - 1e-7))))
                _replay(model, st, key, lambda: _multi_body(model, st, sampler.greedy))
                s += MULTI
        for s in range(s, chunk_end):
            pos = n_prompt + s - 1
            st.token.copy_(out[s - 1].view(1, 1))
            st.pos.fill_(pos)
            kv_len = st.max_len if fast_attn else min(st.max_len, -(-(pos + 1) // BUCKET) * BUCKET)
            _decode_step(model, st, kv_len)
            out[s] = sampler(st.logits)[0]

        hits = (out[step - 1:chunk_end] == EOS).nonzero()
        if hits.numel():
            produced = step - 1 + int(hits[0, 0])
            done = True
            host_tokens.extend(out[len(host_tokens):produced].tolist())
        else:
            host_tokens.extend(out[len(host_tokens):chunk_end].tolist())

        step = chunk_end

        # Live loop detector + KV-cache rollback (runs purely on host tokens; zero extra GPU syncs)
        if loop_guard and not done and loop_breaks < max_loop_breaks and step - last_loop_check >= 64:
            last_loop_check = step
            loop_info = _detect_token_loop(host_tokens)
            if loop_info is not None:
                period, rollback = loop_info
                new_step = max(1, step - rollback)
                loop_toks = set(host_tokens[max(0, new_step - period) : step])
                loop_breaks += 1
                logging.info(
                    "UnlimitedSVG: loop detected (period=%d, rollback=%d at step %d); recovering with localized penalty.",
                    period, rollback, step,
                )
                step = new_step
                host_tokens = host_tokens[:step]
                pen_mask = torch.zeros(D.VOCAB, dtype=torch.bool, device=device)
                if loop_toks:
                    pen_mask[torch.tensor(list(loop_toks), dtype=torch.long, device=device)] = True
                # Run a 48-token loop-breaker burst on the single-step path with localized penalty + temp bump
                recover_temp = min(1.1, max(temperature, 0.55) + 0.15 * loop_breaks)
                recover_pen = 1.15 + 0.05 * loop_breaks
                burst_end = min(max_new_tokens, step + 48)
                for rs in range(step, burst_end):
                    pos = n_prompt + rs - 1
                    st.token.copy_(out[rs - 1].view(1, 1))
                    st.pos.fill_(pos)
                    kv_len = st.max_len if fast_attn else min(st.max_len, -(-(pos + 1) // BUCKET) * BUCKET)
                    _decode_step(model, st, kv_len)
                    nxt_tok = sampler(st.logits, extra_penalize=pen_mask, extra_penalty=recover_pen, temp_override=recover_temp)[0]
                    out[rs] = nxt_tok
                    tid = int(nxt_tok.item())
                    if tid == EOS:
                        produced = rs
                        done = True
                        break
                    host_tokens.append(tid)
                    step = rs + 1
                last_loop_check = step + 64  # give recovery room before re-checking

        # Live <defs>-constrained decoding: parse defined IDs once </defs> closes, then catch & reroute
        # any hallucinated url(#...) / href="#..." reference in-context using the model's own logits!
        if defs_guard and not done and defs_fixes < max_defs_fixes and step - last_defs_check >= 64:
            last_defs_check = step
            if defined_ids is None:
                cur_txt = model.tokenizer.decode(host_tokens, skip_special_tokens=False)
                d_end = cur_txt.find("</defs>")
                if d_end >= 0:
                    d_start = cur_txt.find("<defs")
                    defs_block = cur_txt[max(0, d_start) : d_end]
                    defined_ids = list(dict.fromkeys(_DEF_ID_EXTRACT_RE.findall(defs_block)))
                    defs_checked_chars = d_end + 7
            if defined_ids:
                rb, defs_checked_chars = _find_invalid_ref_rollback(
                    model.tokenizer, host_tokens, set(defined_ids), defs_checked_chars
                )
                if rb is not None:
                    rb_step, prefix, closer, bad_id = rb
                    best_id, best_toks = _select_best_valid_id(
                        model, st, out, n_prompt, rb_step, defined_ids, closer, fast_attn, model.tokenizer
                    )
                    if best_id and best_toks and rb_step + len(best_toks) < max_new_tokens:
                        defs_fixes += 1
                        logging.info(
                            "UnlimitedSVG live <defs> constraint: replaced undefined %s%s%s -> %s%s%s at step %d",
                            prefix, bad_id, closer, prefix, best_id, closer, rb_step,
                        )
                        host_tokens = host_tokens[:rb_step]
                        # Force-feed the chosen valid ID tokens through the decoder to keep KV cache exact
                        for ti, tid in enumerate(best_toks):
                            rs = rb_step + ti
                            out[rs] = tid
                            host_tokens.append(tid)
                            if ti + 1 < len(best_toks):
                                pos = n_prompt + rs
                                st.token.copy_(out[rs].view(1, 1))
                                st.pos.fill_(pos)
                                kv_len = st.max_len if fast_attn else min(st.max_len, -(-(pos + 1) // BUCKET) * BUCKET)
                                _decode_step(model, st, kv_len)
                        step = rb_step + len(best_toks)
                        defs_checked_chars += len(best_id) + len(closer)

        if progress is not None:
            progress(step, max_new_tokens)
        now = time.perf_counter()
        if stream is not None and not done and now - last_stream >= stream_interval:
            streamed_n = len(host_tokens)
            stream(model.tokenizer.decode(host_tokens, skip_special_tokens=False), streamed_n, now - t2)
            last_stream = now
        comfy.model_management.throw_exception_if_processing_interrupted()

    if not done:
        produced = min(len(host_tokens), max_new_tokens)
    tokens = host_tokens[:produced]
    sync()
    t3 = time.perf_counter()
    return model.tokenizer.decode(tokens, skip_special_tokens=False), tokens, t3 - t2, (done or produced < max_new_tokens), loop_breaks


def generate_svg_text(model, pil, max_new_tokens=30000, **kw):
    """Runs one image through Unlimited-SVG. Returns (raw decoded text with EOS stripped, token ids)."""
    device = model.patcher.load_device
    ctx = torch.cuda.device(device) if getattr(device, "type", None) == "cuda" else nullcontext()
    with ctx:
        return _generate_svg_text(model, pil, max_new_tokens=max_new_tokens, **kw)


def _generate_svg_text(model, pil, max_new_tokens=30000, temperature=0.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
                       seed=0, loop_guard=True, defs_guard=True, crop_mode=False, progress=None, timings=None,
                       stream=None, stream_interval=0.3):
    """Runs one image through Unlimited-SVG. Returns (raw decoded text with EOS stripped, token ids)."""
    with torch.inference_mode():
        st, prompt, n_prompt, max_new_tokens, first_logits, t_enc, t_pre = _prefill_image(
            model, pil, max_new_tokens, crop_mode=crop_mode
        )
        text, tokens, t_dec, hit_eos, loop_breaks = _decode_from_prefill(
            model, st, prompt, n_prompt, max_new_tokens, first_logits,
            temperature=temperature, top_p=top_p, top_k=top_k, repetition_penalty=repetition_penalty,
            seed=seed, loop_guard=loop_guard, defs_guard=defs_guard,
            progress=progress, stream=stream, stream_interval=stream_interval,
        )
    if timings is not None:
        timings.update(
            encode=t_enc, prefill=t_pre, decode=t_dec, tokens=len(tokens),
            hit_eos=hit_eos, loop_breaks=loop_breaks,
        )
    return text, tokens


def generate_svg_candidates(model, pil, n_candidates=4, max_new_tokens=30000, temperature=0.6, top_p=1.0, top_k=0,
                            repetition_penalty=1.0, seed=0, loop_guard=True, defs_guard=True, crop_mode=False,
                            progress=None, timings=None, stream=None, stream_interval=0.3):
    """Generates `n_candidates` SVGs for one image while sharing image encoding and prompt prefill KV cache.
    Returns list of (raw_text, tokens, candidate_meta)."""
    device = model.patcher.load_device
    ctx = torch.cuda.device(device) if getattr(device, "type", None) == "cuda" else nullcontext()
    with ctx, torch.inference_mode():
        st, prompt, n_prompt, max_new_tokens, first_logits, t_enc, t_pre = _prefill_image(
            model, pil, max_new_tokens, crop_mode=crop_mode
        )
        # Snapshot only the prompt KV prefix (n_prompt tokens ~ 65-95 MB) so every candidate skips encode + prefill
        prompt_kv = [(k[:, :, :n_prompt].clone(), v[:, :, :n_prompt].clone()) for k, v in st.caches]
        prompt_logits = first_logits.clone()

        results = []
        total_tokens = 0
        total_decode = 0.0
        total_loops = 0
        for ci in range(n_candidates):
            if ci > 0:
                for (k, v), (kp, vp) in zip(st.caches, prompt_kv):
                    k[:, :, :n_prompt].copy_(kp)
                    v[:, :, :n_prompt].copy_(vp)
            # Candidate 0 uses the user's requested temperature; additional candidates gently diversify if temp==0
            cand_temp = temperature if (ci == 0 or temperature > 0.0) else (0.35 + 0.1 * min(ci - 1, 3))
            cand_seed = seed + ci * 1009

            def _cand_prog(step, total, ci=ci):
                if progress is not None:
                    progress(ci * max_new_tokens + step, n_candidates * max_new_tokens)

            text, tokens, t_dec, hit_eos, loop_breaks = _decode_from_prefill(
                model, st, prompt, n_prompt, max_new_tokens, prompt_logits,
                temperature=cand_temp, top_p=top_p, top_k=top_k, repetition_penalty=repetition_penalty,
                seed=cand_seed, loop_guard=loop_guard, defs_guard=defs_guard, progress=_cand_prog,
                stream=(stream if ci == 0 else None), stream_interval=stream_interval,
            )
            total_tokens += len(tokens)
            total_decode += t_dec
            total_loops += loop_breaks
            results.append((text, tokens, {
                "candidate": ci, "seed": cand_seed, "temperature": cand_temp,
                "tokens": len(tokens), "decode": t_dec, "hit_eos": hit_eos, "loop_breaks": loop_breaks,
            }))
        del prompt_kv, prompt_logits
    if timings is not None:
        timings.update(
            encode=t_enc, prefill=t_pre, decode=total_decode, tokens=total_tokens,
            hit_eos=all(r[2]["hit_eos"] for r in results), loop_breaks=total_loops, candidates=n_candidates,
        )
    return results


REFINE_PROMPT = "<image>\n<image>\nAdd missing SVG layers:"


def generate_svg_refinement(model, target_pil, pass1_pil, max_new_tokens=8192, temperature=0.35, seed=0,
                            loop_guard=True, prompt_template=REFINE_PROMPT, timings=None):
    """Closed-loop 2-pass visual refinement: feeds [target_pil, pass1_rendered_pil] into Unlimited-SVG
    and generates pure native SVG <g> layers (plus optional <defs>) covering missing/under-detailed parts."""
    device = model.patcher.load_device
    ctx = torch.cuda.device(device) if getattr(device, "type", None) == "cuda" else nullcontext()
    with ctx, torch.inference_mode():
        st, prompt, n_prompt, max_new_tokens, first_logits, t_enc, t_pre = _prefill_multi_images(
            model, [target_pil, pass1_pil], prompt_template, max_new_tokens
        )
        text, tokens, t_dec, hit_eos, loop_breaks = _decode_from_prefill(
            model, st, prompt, n_prompt, max_new_tokens, first_logits,
            temperature=temperature, seed=seed, loop_guard=loop_guard, defs_guard=False,
        )
    if timings is not None:
        timings.update(encode=t_enc, prefill=t_pre, decode=t_dec, tokens=len(tokens), hit_eos=hit_eos, loop_breaks=loop_breaks)
    return text, tokens


def _forward_prefill_sdpa(net, x, cos, sin, caches, positions, n):
    # Causal prefill with SDPA: same as the per-step path but is_causal instead of an explicit mask.
    for layer, cache in zip(net.model.layers, caches):
        attn = layer.self_attn
        h = layer.input_layernorm(x)
        b = h.shape[0]
        q, k, v = attn.qkv_proj(h).view(b, n, 3, D.HEADS, D.HEAD_DIM).permute(2, 0, 3, 1, 4).unbind(0)
        c, s = cos[None, None], sin[None, None]
        q = q * c + D._rotate_half(q) * s
        k = k * c + D._rotate_half(k) * s
        cache[0].index_copy_(2, positions, k)
        cache[1].index_copy_(2, positions, v)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + attn.o_proj(o.transpose(1, 2).reshape(b, n, D.HIDDEN))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    return net.lm_head(net.model.norm(x[:, -1:]))[:, 0].float()
