import logging
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from safetensors.torch import load_file
from tokenizers import Tokenizer

import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.utils

from . import decoder as D
from . import kernels
from .encoder import ClipEncoder, Projector, SamEncoder, encode_image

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


def load_unlimited_svg(weights_path, tokenizer_path, precision="bf16", use_cuda_graph=True, attention="eager"):
    """attention: "eager" is the upstream math (and the fastest decode with CUDA graphs); "sdpa" uses PyTorch SDPA."""
    dtype = PRECISIONS[precision]
    offload = comfy.model_management.unet_offload_device()
    state_dict = D.fuse_projections(D.stack_expert_weights(load_file(str(weights_path))))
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


def prepare_pixels(pil):
    padded = ImageOps.pad(pil, (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.BICUBIC, color=(PAD_GRAY,) * 3)
    x = torch.from_numpy(np.asarray(padded, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return ((x - 0.5) / 0.5).to(torch.bfloat16).unsqueeze(0)


def padding_box(width, height):
    """Where the image sits inside the 2048 x 2048 padded square (left, top, w, h), as ImageOps.pad places it."""
    if width > height:
        w, h = IMAGE_SIZE, round(height / width * IMAGE_SIZE)
    elif height > width:
        w, h = round(width / height * IMAGE_SIZE), IMAGE_SIZE
    else:
        w = h = IMAGE_SIZE
    return round((IMAGE_SIZE - w) * 0.5), round((IMAGE_SIZE - h) * 0.5), w, h


def build_prompt(tokenizer):
    before, after = PROMPT.split("<image>")
    q = IMAGE_SIZE // PATCH // DOWNSAMPLE
    image = ([IMAGE_TOKEN] * q + [IMAGE_TOKEN]) * q + [IMAGE_TOKEN]
    ids = [BOS] + tokenizer.encode(before, add_special_tokens=False).ids + image + tokenizer.encode(after, add_special_tokens=False).ids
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

    def __call__(self, logits):
        if self.seen is not None:
            penalised = torch.where(logits < 0, logits * self.penalty, logits / self.penalty)
            logits = torch.where(self.seen[None], penalised, logits)
        if self.greedy:
            token = logits.argmax(dim=-1)
        else:
            logits = logits / self.temperature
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


def generate_svg_text(model, pil, max_new_tokens=30000, **kw):
    """Runs one image through Unlimited-SVG. Returns (raw decoded text with EOS stripped, token ids)."""
    device = model.patcher.load_device
    # ComfyUI executes nodes in a worker thread: make the CUDA device current there (Triton launches need it).
    ctx = torch.cuda.device(device) if getattr(device, "type", None) == "cuda" else nullcontext()
    with ctx:
        return _generate_svg_text(model, pil, max_new_tokens=max_new_tokens, **kw)


def _generate_svg_text(model, pil, max_new_tokens=30000, temperature=0.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
                      seed=0, progress=None, timings=None, stream=None, stream_interval=0.3):
    """Runs one image through Unlimited-SVG. Returns the raw decoded text (EOS stripped).
    stream(text, tokens, seconds) is called with the text so far at most every stream_interval seconds."""
    comfy.model_management.load_models_gpu([model.patcher], force_full_load=True)
    net = model.patcher.model
    device = model.patcher.load_device
    dtype = model.dtype
    if model.prompt_ids is None:
        model.prompt_ids = build_prompt(model.tokenizer)
    prompt = model.prompt_ids
    n_prompt = len(prompt)
    max_new_tokens = max(1, min(max_new_tokens, D.MAX_POSITIONS - n_prompt))
    max_len = min(D.MAX_POSITIONS, -(-(n_prompt + max_new_tokens) // BUCKET) * BUCKET)

    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    sync()
    t0 = time.perf_counter()
    with torch.inference_mode():
        pixels = prepare_pixels(pil).to(device)
        autocast = torch.autocast("cuda", dtype=dtype) if device.type == "cuda" else nullcontext()
        with autocast:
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
        sampler = _Sampler(temperature, top_p, top_k, repetition_penalty, seed, prompt, device)
        fast_attn = _fast_ok(model, st) and kernels.FLASH_ENABLED  # one graph for all positions
        multi = (fast_attn and kernels.MULTISTEP_ENABLED and model.use_cuda_graph and type(sampler) is _Sampler
                 and sampler.seen is None and top_k <= 0 and top_p >= 1.0)
        out = st.out[:max_new_tokens] if multi else torch.zeros(max_new_tokens, dtype=torch.long, device=device)
        token = sampler(logits)
        out[0] = token[0]
        sync()
        t2 = time.perf_counter()

        produced = max_new_tokens
        done = False
        step = 1
        streamed, last_stream = [], 0.0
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
            step = chunk_end
            if progress is not None:
                progress(step, max_new_tokens)
            now = time.perf_counter()
            if stream is not None and not done and now - last_stream >= stream_interval:
                streamed.extend(out[len(streamed):step].tolist())
                stream(model.tokenizer.decode(streamed, skip_special_tokens=False), len(streamed), now - t2)
                last_stream = now
            comfy.model_management.throw_exception_if_processing_interrupted()
        if not done:
            hits = (out == EOS).nonzero()
            produced = int(hits[0, 0]) if hits.numel() else max_new_tokens
        tokens = out[:produced].tolist()
        sync()
        t3 = time.perf_counter()
    if timings is not None:
        timings.update(encode=t1 - t0, prefill=t2 - t1, decode=t3 - t2, tokens=len(tokens), hit_eos=done or produced < max_new_tokens)
    return model.tokenizer.decode(tokens, skip_special_tokens=False), tokens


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
