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
        self.q_proj = ops.Linear(HIDDEN, HEADS * HEAD_DIM, bias=False)
        self.k_proj = ops.Linear(HIDDEN, HEADS * HEAD_DIM, bias=False)
        self.v_proj = ops.Linear(HIDDEN, HEADS * HEAD_DIM, bias=False)
        self.o_proj = ops.Linear(HEADS * HEAD_DIM, HIDDEN, bias=False)

    def forward(self, x, cos, sin, cache, write_at, kv_len, mask, exact):
        """x: (1, n, H). cache: (k, v) each (1, heads, max_len, dim). Writes the n new keys at
        positions write_at (LongTensor, n) and attends over cache[:kv_len] with an additive mask
        (n, kv_len) or causal prefill when mask is None."""
        b, n, _ = x.shape
        q = self.q_proj(x).view(b, n, HEADS, HEAD_DIM).transpose(1, 2)
        k = self.k_proj(x).view(b, n, HEADS, HEAD_DIM).transpose(1, 2)
        v = self.v_proj(x).view(b, n, HEADS, HEAD_DIM).transpose(1, 2)
        cos, sin = cos[None, None], sin[None, None]
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        k_cache, v_cache = cache
        k_cache.index_copy_(2, write_at, k)
        v_cache.index_copy_(2, write_at, v)
        keys, values = k_cache[:, :, :kv_len], v_cache[:, :, :kv_len]
        if exact:
            scores = torch.matmul(q, keys.transpose(2, 3)) / math.sqrt(HEAD_DIM)
            if mask is not None:
                scores = scores + mask
            probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            out = torch.matmul(probs, values)
        else:
            out = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
        return self.o_proj(out.transpose(1, 2).reshape(b, n, HIDDEN))


class MLP(nn.Module):
    def __init__(self, inter):
        super().__init__()
        self.gate_proj = ops.Linear(HIDDEN, inter, bias=False)
        self.up_proj = ops.Linear(HIDDEN, inter, bias=False)
        self.down_proj = ops.Linear(inter, HIDDEN, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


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
