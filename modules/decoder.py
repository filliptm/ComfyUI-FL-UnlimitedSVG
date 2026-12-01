"""DeepSeek-V2 style MoE language model used by Unlimited-SVG (DeepSeek-OCR decoder, 3B total, ~0.6B active).

12 layers, hidden 1280, 10 heads of 128 (plain multi-head attention with RoPE, no MLA), layer 0 dense,
layers 1-11 MoE with 64 routed experts (top-6, softmax, unnormalised) plus 2 shared experts.
Runs in bf16 with the same op order and precisions as the upstream code under bf16 autocast.

Routed experts are stored stacked (one tensor per projection per layer) so a decode step can
gather the six active experts and run them with two batched matmuls; decode steps are captured
in CUDA graphs per KV-length bucket.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.ops

from . import kernels

ops = comfy.ops.disable_weight_init

HIDDEN = 1280
HEADS = 10
HEAD_DIM = 128
LAYERS = 12
VOCAB = 129280
DENSE_INTER = 6848
MOE_INTER = 896
EXPERTS = 64
TOP_K = 6
SHARED = 2
ROPE_THETA = 10000.0
RMS_EPS = 1e-6
MAX_POSITIONS = 32768


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=RMS_EPS):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * h.to(dtype)


def rope_tables(positions, device, dtype):
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.int64, device=device).float() / HEAD_DIM))
    freqs = positions.float()[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        # q, k and v projections fused into one matrix (rows q | k | v); see fuse_projections.
        self.qkv_proj = ops.Linear(HIDDEN, 3 * HEADS * HEAD_DIM, bias=False)
        self.o_proj = ops.Linear(HEADS * HEAD_DIM, HIDDEN, bias=False)

    def forward(self, x, cos, sin, cache, write_at, kv_len, mask, exact):
        """x: (1, n, H). cache: (k, v) each (1, heads, max_len, dim). Writes the n new keys at
        positions write_at (LongTensor, n) and attends over cache[:kv_len] with an additive mask
        (n, kv_len) or causal prefill when mask is None."""
        b, n, _ = x.shape
        q, k, v = self.qkv_proj(x).view(b, n, 3, HEADS, HEAD_DIM).permute(2, 0, 3, 1, 4).unbind(0)
        cos, sin = cos[None, None], sin[None, None]
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        k_cache, v_cache = cache
        k_cache.index_copy_(2, write_at, k)
        v_cache.index_copy_(2, write_at, v)
        out = attend(q, k_cache, v_cache, kv_len, mask, exact)
        return self.o_proj(out.transpose(1, 2).reshape(b, n, HIDDEN))


def attend(q, k_cache, v_cache, kv_len, mask, exact):
    keys, values = k_cache[:, :, :kv_len], v_cache[:, :, :kv_len]
    if exact:
        scores = torch.matmul(q, keys.transpose(2, 3)) / math.sqrt(HEAD_DIM)
        if mask is not None:
            scores = scores + mask
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        return torch.matmul(probs, values)
    return F.scaled_dot_product_attention(q, keys, values, attn_mask=mask)


class MLP(nn.Module):
    def __init__(self, inter):
        super().__init__()
        # gate and up projections fused into one matrix (rows gate | up); see fuse_projections.
        self.gate_up_proj = ops.Linear(HIDDEN, 2 * inter, bias=False)
        self.down_proj = ops.Linear(inter, HIDDEN, bias=False)

    def forward(self, x):
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(EXPERTS, HIDDEN))


class MoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = Gate()
        # Stacked routed experts: gate/up (E, inter, H), down (E, H, inter).
        self.experts_gate = nn.Parameter(torch.empty(EXPERTS, MOE_INTER, HIDDEN))
        self.experts_up = nn.Parameter(torch.empty(EXPERTS, MOE_INTER, HIDDEN))
        self.experts_down = nn.Parameter(torch.empty(EXPERTS, HIDDEN, MOE_INTER))
        self.shared_experts = MLP(MOE_INTER * SHARED)

    def forward(self, x):
        shape = x.shape
        h = x.reshape(-1, shape[-1])
        # Upstream computes the router in fp32 under bf16 autocast, i.e. a bf16 matmul, then fp32 softmax.
        scores = F.linear(h, self.gate.weight.to(h.dtype)).softmax(dim=-1, dtype=torch.float32)
        weights, idx = torch.topk(scores, k=TOP_K, dim=-1, sorted=False)
        if h.shape[0] <= 8:
            out = self._decode(h, idx, weights)
        else:
            out = self._prefill(h, idx, weights)
        return out.view(shape) + self.shared_experts(x)

    def _decode(self, h, idx, weights):
        if (h.is_cuda and h.dtype == torch.bfloat16 and self.experts_gate.is_cuda and kernels.enabled(h.device)
                and kernels.capture_safe()):
            return kernels.moe_experts(h, idx, weights, self.experts_gate, self.experts_up, self.experts_down)
        return self._decode_torch(h, idx, weights)

    def _decode_torch(self, h, idx, weights):
        n = h.shape[0]
        flat = idx.reshape(-1)
        wg = self.experts_gate.index_select(0, flat)
        wu = self.experts_up.index_select(0, flat)
        wd = self.experts_down.index_select(0, flat)
        xs = h.repeat_interleave(TOP_K, dim=0).unsqueeze(1)  # (n*k, 1, H)
        act = F.silu(torch.bmm(xs, wg.transpose(1, 2))) * torch.bmm(xs, wu.transpose(1, 2))
        y = torch.bmm(act, wd.transpose(1, 2)).view(n, TOP_K, HIDDEN)
        return (y.float() * weights.unsqueeze(-1)).sum(dim=1).to(h.dtype)

    def _prefill(self, h, idx, weights):
        flat = idx.view(-1)
        order = flat.argsort()
        tokens = h[order // TOP_K]
        counts = torch.bincount(flat, minlength=EXPERTS).tolist()
        outs, start = [], 0
        for e, count in enumerate(counts):
            if count == 0:
                continue
            t = tokens[start:start + count]
            act = F.silu(F.linear(t, self.experts_gate[e])) * F.linear(t, self.experts_up[e])
            outs.append(F.linear(act, self.experts_down[e]))
            start += count
        outs = torch.cat(outs, dim=0)
        y = torch.empty_like(outs)
        y[order] = outs
        return (y.view(*idx.shape, -1).float() * weights.unsqueeze(-1)).sum(dim=1).to(h.dtype)


class DecoderLayer(nn.Module):
    def __init__(self, index):
        super().__init__()
        self.self_attn = Attention()
        self.mlp = MLP(DENSE_INTER) if index == 0 else MoE()
        self.input_layernorm = RMSNorm(HIDDEN)
        self.post_attention_layernorm = RMSNorm(HIDDEN)

    def forward(self, x, cos, sin, cache, write_at, kv_len, mask, exact):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache, write_at, kv_len, mask, exact)
        return x + self.mlp(self.post_attention_layernorm(x))


def fuse_projections(state_dict):
    """Concatenates q/k/v and gate/up projection weights (upstream keys) into qkv_proj / gate_up_proj."""
    out = dict(state_dict)
    for key in [k for k in state_dict if k.endswith("self_attn.q_proj.weight")]:
        prefix = key[: -len("q_proj.weight")]
        out[prefix + "qkv_proj.weight"] = torch.cat([out.pop(prefix + p + "_proj.weight") for p in "qkv"], dim=0)
    for key in [k for k in state_dict if k.endswith("gate_proj.weight") and ".experts." not in k]:
        prefix = key[: -len("gate_proj.weight")]
        out[prefix + "gate_up_proj.weight"] = torch.cat([out.pop(prefix + "gate_proj.weight"), out.pop(prefix + "up_proj.weight")], dim=0)
    return out


def make_workspace(device):
    return kernels.Workspace(device, HIDDEN, HEADS, HEAD_DIM, EXPERTS, TOP_K, MOE_INTER, MOE_INTER * SHARED, DENSE_INTER)


def decode_layer_fast(layer, ws, cos_all, sin_all, pos, cache, kv_len, mask, exact, next_norm):
    """One decoder layer for a single token with the Triton kernels, entirely in preallocated buffers.
    ws.x = residual (updated in place), ws.h = input-normed residual; on return ws.h holds the residual normed
    with next_norm, so the next layer's input norm is fused with the residual add."""
    attn = layer.self_attn
    kernels.gemv(ws.h, attn.qkv_proj.weight, ws.qkv)
    kernels.rope_cache(ws.qkv, cos_all, sin_all, pos, cache[0], cache[1], HEADS, HEAD_DIM, ws.q)
    o = attend_fast(ws.q, cache, pos, kv_len, mask, exact, ws)
    kernels.gemv(o, attn.o_proj.weight, ws.o)
    kernels.add_rmsnorm(ws.x, ws.o, layer.post_attention_layernorm.weight, RMS_EPS, ws.x, ws.h)
    mlp = layer.mlp
    if isinstance(mlp, MoE):
        sh = mlp.shared_experts
        side = _side_stream(ws.h.device) if kernels.PARALLEL_ENABLED else None
        if side is not None:  # shared experts run on a parallel branch (overlaps the routed experts in the CUDA graph)
            main = torch.cuda.current_stream(ws.h.device)
            side.wait_stream(main)
            with torch.cuda.stream(side):
                kernels.gemv(kernels.gemv_glu(ws.h, sh.gate_up_proj.weight, ws.sact), sh.down_proj.weight, ws.sh)
        else:
            kernels.gemv(kernels.gemv_glu(ws.h, sh.gate_up_proj.weight, ws.sact), sh.down_proj.weight, ws.sh)
        kernels.router_topk(ws.h, mlp.gate.weight, TOP_K, ws.logits, ws.idx, ws.wt)
        kernels.moe_expert_outputs(ws.h, ws.idx, mlp.experts_gate, mlp.experts_up, mlp.experts_down, ws.act, ws.y)
        if side is not None:
            main.wait_stream(side)
        m = kernels.moe_combine(ws.y, ws.wt, ws.sh, ws.m)
    else:
        m = kernels.gemv(kernels.gemv_glu(ws.h, mlp.gate_up_proj.weight, ws.dact), mlp.down_proj.weight, ws.m)
    kernels.add_rmsnorm(ws.x, m, next_norm.weight, RMS_EPS, ws.x, ws.h)


_SIDE = {}


def _side_stream(device):
    """A second stream for intra-step parallel branches; only used while capturing a CUDA graph."""
    if not torch.cuda.is_current_stream_capturing():
        return None
    key = str(device)
    if key not in _SIDE:
        _SIDE[key] = torch.cuda.Stream(device=device)
    return _SIDE[key]


def attend_fast(q, cache, pos, kv_len, mask, exact, ws=None):
    if kernels.FLASH_ENABLED:
        return kernels.flash_decode(q, cache[0], cache[1], pos, ws.flash if ws is not None else None)
    return attend(q.view(1, HEADS, 1, HEAD_DIM), cache[0], cache[1], kv_len, mask, exact).reshape(HEADS * HEAD_DIM)


def stack_expert_weights(state_dict):
    """Converts upstream per-expert keys (mlp.experts.N.{gate,up,down}_proj.weight) to stacked tensors."""
    out = {}
    experts = {}
    for key, value in state_dict.items():
        if ".mlp.experts." in key:
            prefix, rest = key.split(".mlp.experts.", 1)
            e, proj = rest.split(".", 1)
            experts.setdefault(prefix, {}).setdefault(proj.split("_proj")[0], {})[int(e)] = value
        else:
            out[key] = value
    for prefix, projs in experts.items():
        for proj, tensors in projs.items():
            out[f"{prefix}.mlp.experts_{proj}"] = torch.stack([tensors[i] for i in range(len(tensors))])
    return out
