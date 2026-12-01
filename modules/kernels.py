"""Optional Triton kernels for decode. Every kernel has a pure-PyTorch fallback (the original code path),
used when Triton (or triton-windows) is missing, the GPU has no bf16 support, or FL_USVG_DISABLE_TRITON=1.

The kernels keep the original rounding points (bf16 after every op that was bf16 before), so they change
only summation order inside dot products."""
import logging
import os

import torch

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except Exception:  # ImportError, or a broken Triton install
    triton = tl = None
    _HAVE_TRITON = False

_STATE = {}
# Step-level switches (for testing). FL_USVG_FUSED=0 keeps the original per-op decode layer (only the MoE kernel stays).
FUSED_ENABLED = os.environ.get("FL_USVG_FUSED", "1") not in ("0", "false", "False")
# FL_USVG_FLASH=0 keeps the eager attention inside the fused decode path.
FLASH_ENABLED = os.environ.get("FL_USVG_FLASH", "1") not in ("0", "false", "False")
# FL_USVG_PARALLEL=0 disables the parallel shared-expert branch inside the captured graph.
PARALLEL_ENABLED = os.environ.get("FL_USVG_PARALLEL", "1") not in ("0", "false", "False")
# FL_USVG_MULTISTEP=0 keeps one decode step (and host-side sampling) per graph replay.
MULTISTEP_ENABLED = os.environ.get("FL_USVG_MULTISTEP", "1") not in ("0", "false", "False")


def capture_safe():
    """False while capturing a CUDA graph under the cudaMallocAsync allocator: tensors allocated during that capture
    have no backing memory yet and Triton's launcher rejects them, so only preallocated buffers may be passed."""
    if not torch.cuda.is_current_stream_capturing():
        return True
    try:
        return torch.cuda.get_allocator_backend() != "cudaMallocAsync"
    except Exception:
        return False


class Workspace:
    """Preallocated decode buffers for the fused single-token path (allocated outside graph capture)."""

    def __init__(self, device, hidden, heads, head_dim, experts, top_k, moe_inter, shared_inter, dense_inter):
        bf, f32 = torch.bfloat16, torch.float32
        e = lambda *shape, dtype=bf: torch.empty(*shape, device=device, dtype=dtype)
        self.x, self.h = e(hidden), e(hidden)
        self.qkv, self.q, self.attn, self.o = e(3 * heads * head_dim), e(heads * head_dim), e(heads * head_dim), e(hidden)
        parts = FLASH_PARTS
        self.flash = (e(heads * parts, dtype=f32), e(heads * parts, dtype=f32), e(heads * parts, head_dim, dtype=f32), self.attn)
        self.logits = e(experts)
        self.idx, self.wt = e(1, top_k, dtype=torch.int64), e(1, top_k, dtype=f32)
        self.act, self.y = e(top_k, moe_inter), e(top_k, hidden)
        self.sact, self.sh, self.m = e(shared_inter), e(hidden), e(hidden)
        self.dact = e(dense_inter)


def enabled(device=None):
    """True when the Triton decode kernels can be used on this device."""
    key = str(device)
    if key not in _STATE:
        ok = _HAVE_TRITON and os.environ.get("FL_USVG_DISABLE_TRITON", "0") not in ("1", "true", "True")
        if ok:
            try:
                dev = torch.device(device) if device is not None else torch.device("cuda")
                ok = dev.type == "cuda" and torch.cuda.is_available() and torch.cuda.get_device_capability(dev) >= (8, 0)
            except Exception:
                ok = False
        if not ok and _HAVE_TRITON is False:
            logging.info("UnlimitedSVG: Triton not available, using the PyTorch decode path.")
        _STATE[key] = ok
    return _STATE[key]


if _HAVE_TRITON:

    def _cfgs(names, values):
        return [triton.Config(dict(zip(names, v[:-1])), num_warps=v[-1]) for v in values]

    @triton.autotune(
        configs=_cfgs(("BLOCK_I", "BLOCK_H"), [(8, 256, 2), (16, 256, 4), (16, 128, 4), (32, 128, 4), (32, 256, 8), (8, 512, 4),
                                                (4, 256, 2), (4, 512, 4), (2, 512, 2), (8, 128, 2), (16, 512, 8), (4, 1024, 4)]),
        key=["H", "I"],
    )
    @triton.jit
    def _moe_gate_up_kernel(x_ptr, idx_ptr, wg_ptr, wu_ptr, act_ptr, H: tl.constexpr, I: tl.constexpr, TOPK: tl.constexpr,
                            BLOCK_I: tl.constexpr, BLOCK_H: tl.constexpr):
        p = tl.program_id(0)
        ib = tl.program_id(1)
        t = p // TOPK
        e = tl.load(idx_ptr + p).to(tl.int64)
        rows = ib * BLOCK_I + tl.arange(0, BLOCK_I)
        rmask = rows < I
        acc_g = tl.zeros([BLOCK_I], dtype=tl.float32)
        acc_u = tl.zeros([BLOCK_I], dtype=tl.float32)
        base = e * I * H
        for h0 in range(0, H, BLOCK_H):
            cols = h0 + tl.arange(0, BLOCK_H)
            cmask = cols < H
            x = tl.load(x_ptr + t * H + cols, mask=cmask, other=0.0).to(tl.float32)
            offs = base + rows[:, None] * H + cols[None, :]
            m2 = rmask[:, None] & cmask[None, :]
            wg = tl.load(wg_ptr + offs, mask=m2, other=0.0).to(tl.float32)
            acc_g += tl.sum(wg * x[None, :], axis=1)
            wu = tl.load(wu_ptr + offs, mask=m2, other=0.0).to(tl.float32)
            acc_u += tl.sum(wu * x[None, :], axis=1)
        g = acc_g.to(tl.bfloat16).to(tl.float32)
        s = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
        u = acc_u.to(tl.bfloat16).to(tl.float32)
        tl.store(act_ptr + p * I + rows, (s * u).to(tl.bfloat16), mask=rmask)

    @triton.autotune(
        configs=_cfgs(("BLOCK_O", "BLOCK_K"), [(8, 128, 2), (16, 128, 4), (16, 64, 2), (32, 128, 4), (8, 256, 4), (32, 64, 4),
                                                (4, 256, 2), (4, 128, 2), (2, 256, 2), (8, 512, 4), (16, 256, 8)]),
        key=["H", "I"],
    )
    @triton.jit
    def _moe_down_kernel(act_ptr, idx_ptr, wd_ptr, out_ptr, H: tl.constexpr, I: tl.constexpr,
                         BLOCK_O: tl.constexpr, BLOCK_K: tl.constexpr):
        p = tl.program_id(0)
        ob = tl.program_id(1)
        e = tl.load(idx_ptr + p).to(tl.int64)
        rows = ob * BLOCK_O + tl.arange(0, BLOCK_O)
        rmask = rows < H
        acc = tl.zeros([BLOCK_O], dtype=tl.float32)
        base = e * H * I
        for k0 in range(0, I, BLOCK_K):
            cols = k0 + tl.arange(0, BLOCK_K)
            cmask = cols < I
            a = tl.load(act_ptr + p * I + cols, mask=cmask, other=0.0).to(tl.float32)
            w = tl.load(wd_ptr + base + rows[:, None] * I + cols[None, :], mask=rmask[:, None] & cmask[None, :], other=0.0).to(tl.float32)
            acc += tl.sum(w * a[None, :], axis=1)
        tl.store(out_ptr + p * H + rows, acc.to(tl.bfloat16), mask=rmask)


def moe_experts(h, idx, weights, w_gate, w_up, w_down):
    """Routed experts for a few tokens, reading expert weights in place.
    h (n, H) bf16, idx (n, k) int64, weights (n, k) fp32; w_gate/w_up (E, I, H), w_down (E, H, I).
    Returns (n, H) bf16 = sum_k weights * expert_k(h), with each expert output rounded to bf16 like the per-expert Linear path."""
    n, H = h.shape
    k = idx.shape[1]
    I = w_gate.shape[1]
    flat = idx.reshape(-1).contiguous()
    h = h.contiguous()
    act = torch.empty(n * k, I, device=h.device, dtype=torch.bfloat16)
    _moe_gate_up_kernel[lambda meta: (n * k, triton.cdiv(I, meta["BLOCK_I"]))](h, flat, w_gate, w_up, act, H=H, I=I, TOPK=k)
    out = torch.empty(n * k, H, device=h.device, dtype=torch.bfloat16)
    _moe_down_kernel[lambda meta: (n * k, triton.cdiv(H, meta["BLOCK_O"]))](act, flat, w_down, out, H=H, I=I)
    return (out.view(n, k, H).float() * weights.unsqueeze(-1)).sum(dim=1).to(h.dtype)


# ---------------------------------------------------------------- step 2: fused small ops (fixed configs: no autotune,
# so kernels that write in place are never re-run by a benchmark)

if _HAVE_TRITON:

    @triton.jit
    def _add_rmsnorm_kernel(x_ptr, d_ptr, w_ptr, xo_ptr, ho_ptr, eps, N: tl.constexpr, BLOCK: tl.constexpr, HAS_D: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        m = cols < N
        x = tl.load(x_ptr + row * N + cols, mask=m, other=0.0)
        if HAS_D:
            d = tl.load(d_ptr + row * N + cols, mask=m, other=0.0)
            x = (x.to(tl.float32) + d.to(tl.float32)).to(tl.bfloat16)  # residual add in bf16
            tl.store(xo_ptr + row * N + cols, x, mask=m)
        h = x.to(tl.float32)
        var = tl.sum(h * h, axis=0) / N
        hn = (h * (1.0 / tl.sqrt(var + eps))).to(tl.bfloat16).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=m, other=0.0).to(tl.float32)
        tl.store(ho_ptr + row * N + cols, (w * hn).to(tl.bfloat16), mask=m)

    @triton.jit
    def _rope_cache_kernel(qkv_ptr, cos_ptr, sin_ptr, pos_ptr, kc_ptr, vc_ptr, q_ptr, MAXLEN, HEADS: tl.constexpr, D: tl.constexpr):
        hd = tl.program_id(0)  # head
        half: tl.constexpr = D // 2
        pos = tl.load(pos_ptr).to(tl.int64)
        i = tl.arange(0, D)
        rot = tl.where(i < half, i + half, i - half)
        sign = tl.where(i < half, -1.0, 1.0)
        c = tl.load(cos_ptr + pos * D + i).to(tl.float32)
        s = tl.load(sin_ptr + pos * D + i).to(tl.float32)
        q = tl.load(qkv_ptr + hd * D + i).to(tl.float32)
        qr = tl.load(qkv_ptr + hd * D + rot).to(tl.float32) * sign
        qo = ((q * c).to(tl.bfloat16).to(tl.float32) + (qr * s).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        tl.store(q_ptr + hd * D + i, qo)
        kb = HEADS * D
        k = tl.load(qkv_ptr + kb + hd * D + i).to(tl.float32)
        kr = tl.load(qkv_ptr + kb + hd * D + rot).to(tl.float32) * sign
        ko = ((k * c).to(tl.bfloat16).to(tl.float32) + (kr * s).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        dst = (hd * MAXLEN + pos) * D + i
        tl.store(kc_ptr + dst, ko)
        v = tl.load(qkv_ptr + 2 * kb + hd * D + i)
        tl.store(vc_ptr + dst, v)

    @triton.jit
    def _silu_mul_kernel(gu_ptr, out_ptr, I: tl.constexpr, BLOCK: tl.constexpr):
        b = tl.program_id(0)
        cols = b * BLOCK + tl.arange(0, BLOCK)
        m = cols < I
        g = tl.load(gu_ptr + cols, mask=m, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + I + cols, mask=m, other=0.0).to(tl.float32)
        s = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
        tl.store(out_ptr + cols, (s * u).to(tl.bfloat16), mask=m)

    @triton.jit
    def _router_kernel(h_ptr, w_ptr, idx_ptr, wt_ptr, H: tl.constexpr, E: tl.constexpr, K: tl.constexpr, BLOCK_H: tl.constexpr):
        e = tl.arange(0, E)
        acc = tl.zeros([E], dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            cols = h0 + tl.arange(0, BLOCK_H)
            x = tl.load(h_ptr + cols).to(tl.float32)
            w = tl.load(w_ptr + e[:, None] * H + cols[None, :]).to(tl.float32)
            acc += tl.sum(w * x[None, :], axis=1)
        logits = acc.to(tl.bfloat16).to(tl.float32)  # router matmul is bf16 upstream (autocast)
        mx = tl.max(logits, axis=0)
        ex = tl.exp(logits - mx)
        p = ex / tl.sum(ex, axis=0)
        for k in tl.static_range(K):
            best = tl.max(p, axis=0)
            j = tl.min(tl.where(p == best, e, E), axis=0)
            tl.store(idx_ptr + k, j.to(tl.int64))
            tl.store(wt_ptr + k, best)
            p = tl.where(e == j, -1.0, p)

    @triton.jit
    def _topk_softmax_kernel(logit_ptr, idx_ptr, wt_ptr, E: tl.constexpr, K: tl.constexpr):
        e = tl.arange(0, E)
        logits = tl.load(logit_ptr + e).to(tl.float32)
        mx = tl.max(logits, axis=0)
        ex = tl.exp(logits - mx)
        p = ex / tl.sum(ex, axis=0)
        for k in tl.static_range(K):
            best = tl.max(p, axis=0)
            j = tl.min(tl.where(p == best, e, E), axis=0)
            tl.store(idx_ptr + k, j.to(tl.int64))
            tl.store(wt_ptr + k, best)
            p = tl.where(e == j, -1.0, p)

    @triton.jit
    def _moe_combine_kernel(y_ptr, wt_ptr, sh_ptr, out_ptr, H: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
        b = tl.program_id(0)
        cols = b * BLOCK + tl.arange(0, BLOCK)
        m = cols < H
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for k in tl.static_range(K):
            w = tl.load(wt_ptr + k)
            acc += tl.load(y_ptr + k * H + cols, mask=m, other=0.0).to(tl.float32) * w
        routed = acc.to(tl.bfloat16).to(tl.float32)
        sh = tl.load(sh_ptr + cols, mask=m, other=0.0).to(tl.float32)
        tl.store(out_ptr + cols, (routed + sh).to(tl.bfloat16), mask=m)


def add_rmsnorm(x, delta, weight, eps, xo=None, ho=None):
    """x (N,) residual, delta (N,) or None, weight (N,). Returns (new residual, normed) for one token, bf16.
    xo may alias x (in-place residual update)."""
    N = x.shape[-1]
    if xo is None:
        xo = torch.empty_like(x) if delta is not None else x
    if ho is None:
        ho = torch.empty_like(x)
    _add_rmsnorm_kernel[(1,)](x, delta if delta is not None else x, weight, xo, ho, eps, N=N, BLOCK=triton.next_power_of_2(N),
                              HAS_D=delta is not None, num_warps=4)
    return xo, ho


def rope_cache(qkv, cos_all, sin_all, pos, k_cache, v_cache, heads, dim, q=None):
    """qkv (3*heads*dim,) -> rope'd q (heads*dim,); writes rope'd k and v at pos into (1, heads, max_len, dim) caches."""
    if q is None:
        q = torch.empty(heads * dim, device=qkv.device, dtype=qkv.dtype)
    _rope_cache_kernel[(heads,)](qkv, cos_all, sin_all, pos, k_cache, v_cache, q, k_cache.shape[2], HEADS=heads, D=dim, num_warps=1)
    return q


def silu_mul(gu):
    I = gu.shape[-1] // 2
    out = torch.empty(I, device=gu.device, dtype=gu.dtype)
    BLOCK = 1024
    _silu_mul_kernel[(triton.cdiv(I, BLOCK),)](gu, out, I=I, BLOCK=BLOCK, num_warps=4)
    return out


def router_topk(h, gate_weight, k, logits=None, idx=None, wt=None):
    """Router: bf16 logits (GEMV, fp32 accumulation as upstream), fp32 softmax and top-k in one small kernel."""
    E = gate_weight.shape[0]
    logits = gemv(h, gate_weight, logits)
    if idx is None:
        idx = torch.empty(1, k, device=h.device, dtype=torch.int64)
    if wt is None:
        wt = torch.empty(1, k, device=h.device, dtype=torch.float32)
    _topk_softmax_kernel[(1,)](logits, idx, wt, E=E, K=k, num_warps=1)
    return idx, wt


def moe_expert_outputs(h, idx, w_gate, w_up, w_down, act=None, out=None):
    """Per-expert outputs (k, H) bf16 for one token (no weighting)."""
    k = idx.shape[1]
    I, H = w_gate.shape[1], w_gate.shape[2]
    flat = idx.reshape(-1)
    if act is None:
        act = torch.empty(k, I, device=h.device, dtype=torch.bfloat16)
    _moe_gate_up_kernel[lambda meta: (k, triton.cdiv(I, meta["BLOCK_I"]))](h, flat, w_gate, w_up, act, H=H, I=I, TOPK=k)
    if out is None:
        out = torch.empty(k, H, device=h.device, dtype=torch.bfloat16)
    _moe_down_kernel[lambda meta: (k, triton.cdiv(H, meta["BLOCK_O"]))](act, flat, w_down, out, H=H, I=I)
    return out


def moe_combine(y, wt, shared, out=None):
    H = y.shape[-1]
    if out is None:
        out = torch.empty(H, device=y.device, dtype=y.dtype)
    BLOCK = 512
    _moe_combine_kernel[(triton.cdiv(H, BLOCK),)](y, wt, shared, out, H=H, K=y.shape[0], BLOCK=BLOCK, num_warps=4)
    return out


# ---------------------------------------------------------------- step 3: flash-decoding (split-K) attention for one query.
# The live length (pos + 1) is read from a device tensor and split into a fixed number of parts per head, so one
# CUDA graph serves every context length with full parallelism.

FLASH_PARTS = int(os.environ.get("FL_USVG_FLASH_PARTS", 64))
FLASH_BLOCK_N = 64

if _HAVE_TRITON:

    @triton.jit
    def _flash_split_kernel(q_ptr, k_ptr, v_ptr, pos_ptr, m_ptr, l_ptr, acc_ptr, MAXLEN, scale,
                            D: tl.constexpr, PARTS: tl.constexpr, BLOCK_N: tl.constexpr):
        hd = tl.program_id(0)
        sp = tl.program_id(1)
        L = tl.load(pos_ptr).to(tl.int32) + 1
        chunk = tl.cdiv(tl.cdiv(L, PARTS), BLOCK_N) * BLOCK_N
        start = sp * chunk
        end = tl.minimum(start + chunk, L)
        d = tl.arange(0, D)
        q = tl.load(q_ptr + hd * D + d).to(tl.float32)
        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([D], dtype=tl.float32)
        base = hd.to(tl.int64) * MAXLEN * D
        for n0 in range(start, end, BLOCK_N):
            n = n0 + tl.arange(0, BLOCK_N)
            valid = n < end
            kv_off = base + n[:, None].to(tl.int64) * D + d[None, :]
            k = tl.load(k_ptr + kv_off, mask=valid[:, None], other=0.0).to(tl.float32)
            s = tl.sum(k * q[None, :], axis=1)
            # eager path: bf16 QK^T, then a bf16 division by sqrt(D)
            s = (s.to(tl.bfloat16).to(tl.float32) / scale).to(tl.bfloat16).to(tl.float32)
            s = tl.where(valid, s, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=0))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            v = tl.load(v_ptr + kv_off, mask=valid[:, None], other=0.0).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new
        o = hd * PARTS + sp
        tl.store(m_ptr + o, m_i)
        tl.store(l_ptr + o, l_i)
        tl.store(acc_ptr + o * D + d, acc)

    @triton.jit
    def _flash_reduce_kernel(m_ptr, l_ptr, acc_ptr, out_ptr, D: tl.constexpr, PARTS: tl.constexpr):
        hd = tl.program_id(0)
        sidx = tl.arange(0, PARTS)
        d = tl.arange(0, D)
        mm = tl.load(m_ptr + hd * PARTS + sidx)
        M = tl.max(mm, axis=0)
        w = tl.where(mm > -float("inf"), tl.exp(mm - M), 0.0)
        den = tl.sum(w * tl.load(l_ptr + hd * PARTS + sidx), axis=0)
        a = tl.load(acc_ptr + (hd * PARTS + sidx)[:, None] * D + d[None, :])
        num = tl.sum(w[:, None] * a, axis=0)
        tl.store(out_ptr + hd * D + d, (num / den).to(tl.bfloat16))


def flash_decode(q, k_cache, v_cache, pos, ws=None):
    """q (heads*dim,) bf16; caches (1, heads, max_len, dim); attends over positions 0..pos. Returns (heads*dim,) bf16.
    ws: optional preallocated (m, l, acc, out) buffers."""
    heads, maxlen, dim = k_cache.shape[1], k_cache.shape[2], k_cache.shape[3]
    parts = FLASH_PARTS
    if ws is not None:
        m, l, acc, out = ws
    else:
        m = torch.empty(heads * parts, device=q.device, dtype=torch.float32)
        l = torch.empty_like(m)
        acc = torch.empty(heads * parts, dim, device=q.device, dtype=torch.float32)
        out = None
    _flash_split_kernel[(heads, parts)](q, k_cache, v_cache, pos, m, l, acc, maxlen, float(dim) ** 0.5,
                                        D=dim, PARTS=parts, BLOCK_N=FLASH_BLOCK_N, num_warps=4)
    if out is None:
        out = torch.empty(heads * dim, device=q.device, dtype=q.dtype)
    _flash_reduce_kernel[(heads,)](m, l, acc, out, D=dim, PARTS=parts, num_warps=4)
    return out


# ---------------------------------------------------------------- extra: single-token GEMV (y = W x) with optional fused
# SiLU(gate) * up epilogue. Small decode matrices run well below bandwidth through generic BLAS GEMV paths.

if _HAVE_TRITON:

    @triton.autotune(
        configs=_cfgs(("BLOCK_R", "BLOCK_C"), [(4, 256, 2), (8, 256, 4), (8, 128, 2), (16, 128, 4), (4, 512, 4), (16, 256, 8), (2, 512, 2), (32, 64, 4)]),
        key=["R", "C", "GLU"],
    )
    @triton.jit
    def _gemv_kernel(x_ptr, w_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr, GLU: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
        rb = tl.program_id(0)
        rows = rb * BLOCK_R + tl.arange(0, BLOCK_R)
        rmask = rows < R
        acc = tl.zeros([BLOCK_R], dtype=tl.float32)
        if GLU:
            acc_u = tl.zeros([BLOCK_R], dtype=tl.float32)
        for c0 in range(0, C, BLOCK_C):
            cols = c0 + tl.arange(0, BLOCK_C)
            cmask = cols < C
            x = tl.load(x_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
            m2 = rmask[:, None] & cmask[None, :]
            w = tl.load(w_ptr + rows[:, None].to(tl.int64) * C + cols[None, :], mask=m2, other=0.0).to(tl.float32)
            acc += tl.sum(w * x[None, :], axis=1)
            if GLU:  # up rows sit R rows below the gate rows
                wu = tl.load(w_ptr + (rows[:, None] + R).to(tl.int64) * C + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                acc_u += tl.sum(wu * x[None, :], axis=1)
        if GLU:
            g = acc.to(tl.bfloat16).to(tl.float32)
            s = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
            u = acc_u.to(tl.bfloat16).to(tl.float32)
            tl.store(y_ptr + rows, (s * u).to(tl.bfloat16), mask=rmask)
        else:
            tl.store(y_ptr + rows, acc.to(tl.bfloat16), mask=rmask)


def gemv(x, w, y=None):
    """y = w @ x for one token: x (C,) bf16, w (R, C) bf16 -> (R,) bf16 (fp32 accumulation)."""
    R, C = w.shape
    if y is None:
        y = torch.empty(R, device=x.device, dtype=torch.bfloat16)
    _gemv_kernel[lambda meta: (triton.cdiv(R, meta["BLOCK_R"]),)](x, w, y, R=R, C=C, GLU=False)
    return y


def gemv_glu(x, w_gate_up, y=None):
    """bf16(silu(bf16(Wg x)) * bf16(Wu x)) for one token, w_gate_up = [Wg; Wu] (2I, C) -> (I,)."""
    R2, C = w_gate_up.shape
    R = R2 // 2
    if y is None:
        y = torch.empty(R, device=x.device, dtype=torch.bfloat16)
    _gemv_kernel[lambda meta: (triton.cdiv(R, meta["BLOCK_R"]),)](x, w_gate_up, y, R=R, C=C, GLU=True)
    return y
