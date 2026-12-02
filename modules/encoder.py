"""DeepEncoder (SAM ViT-B + CLIP-L) from DeepSeek-OCR, as used by Unlimited-SVG.

Reimplemented on comfy.ops with the upstream parameter names so the checkpoint loads as is.
The math follows deepencoder.py op for op (the model runs under bf16 autocast like upstream);
the only change is that global SAM attention is computed in query chunks, which gives the same
result without materialising the 16k x 16k relative-position bias at 2048 px.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.ops

ops = comfy.ops.disable_weight_init

SAM_WINDOW = 14
SAM_GLOBAL_BLOCKS = (2, 5, 8, 11)
# Query rows per chunk in global SAM attention; bounds the bias tensor to ~1.6 GB at 2048 px.
SAM_QUERY_CHUNK = 4096


# ---------------------------------------------------------------- SAM ViT-B


def _interp_pos_sam(pos, size):
    if pos.shape[1] == size:
        return pos
    new = F.interpolate(pos.permute(0, 3, 1, 2).float(), size=(size, size), mode="bicubic", antialias=True, align_corners=False)
    return new.to(pos.dtype).permute(0, 2, 3, 1)


def _rel_pos(q_size, k_size, rel_pos):
    max_dist = int(2 * max(q_size, k_size) - 1)
    if rel_pos.shape[0] != max_dist:
        dtype = rel_pos.dtype
        resized = F.interpolate(rel_pos.float().reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1), size=max_dist, mode="linear")
        rel_pos = resized.to(dtype).reshape(-1, max_dist).permute(1, 0)
    q_coords = torch.arange(q_size, device=rel_pos.device)[:, None] * max(k_size / q_size, 1.0)
    k_coords = torch.arange(k_size, device=rel_pos.device)[None, :] * max(q_size / k_size, 1.0)
    rel = (q_coords - k_coords) + (k_size - 1) * max(q_size / k_size, 1.0)
    return rel_pos[rel.long()]


class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels))
        self.bias = nn.Parameter(torch.empty(channels))
        self.eps = eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class SamAttention(nn.Module):
    def __init__(self, dim, heads, rel_size):
        super().__init__()
        self.heads = heads
        self.qkv = ops.Linear(dim, dim * 3)
        self.proj = ops.Linear(dim, dim)
        self.rel_pos_h = nn.Parameter(torch.empty(2 * rel_size - 1, dim // heads))
        self.rel_pos_w = nn.Parameter(torch.empty(2 * rel_size - 1, dim // heads))

    def forward(self, x):
        B, H, W, _ = x.shape
        qkv = self.qkv(x).reshape(B, H * W, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, B * self.heads, H * W, -1).unbind(0)
        Rh = _rel_pos(H, H, self.rel_pos_h)
        Rw = _rel_pos(W, W, self.rel_pos_w)
        q4 = q.view(B, self.heads, H * W, -1)
        k4 = k.view(B, self.heads, H * W, -1)
        v4 = v.view(B, self.heads, H * W, -1)
        rows_per_chunk = max(1, SAM_QUERY_CHUNK // W)
        outs = []
        for r0 in range(0, H, rows_per_chunk):
            r1 = min(H, r0 + rows_per_chunk)
            n = (r1 - r0) * W
            r_q = q[:, r0 * W:r1 * W].reshape(B * self.heads, r1 - r0, W, -1)
            rel_h = torch.einsum("bhwc,hkc->bhwk", r_q, Rh[r0:r1]).unsqueeze(-1).reshape(B * self.heads, n, H, 1)
            rel_w = torch.einsum("bhwc,wkc->bhwk", r_q, Rw).unsqueeze(-2).reshape(B * self.heads, n, 1, W)
            bias = (rel_h.view(B, self.heads, n, H, 1) + rel_w.view(B, self.heads, n, 1, W)).view(B, self.heads, n, H * W)
            outs.append(F.scaled_dot_product_attention(q4[:, :, r0 * W:r1 * W], k4, v4, attn_mask=bias))
        out = torch.cat(outs, dim=2) if len(outs) > 1 else outs[0]
        out = out.view(B, self.heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
        return self.proj(out)


class SamMLP(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.lin1 = ops.Linear(dim, hidden)
        self.lin2 = ops.Linear(hidden, dim)

    def forward(self, x):
        return self.lin2(F.gelu(self.lin1(x)))


def _window_partition(x, ws):
    B, H, W, C = x.shape
    ph, pw = (ws - H % ws) % ws, (ws - W % ws) % ws
    if ph or pw:
        x = F.pad(x, (0, 0, 0, pw, 0, ph))
    Hp, Wp = H + ph, W + pw
    x = x.view(B, Hp // ws, ws, Wp // ws, ws, C).permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws, ws, C)
    return x, (Hp, Wp)


def _window_unpartition(x, ws, pad_hw, hw):
    Hp, Wp = pad_hw
    H, W = hw
    B = x.shape[0] // (Hp * Wp // ws // ws)
    x = x.view(B, Hp // ws, Wp // ws, ws, ws, -1).permute(0, 1, 3, 2, 4, 5).contiguous().view(B, Hp, Wp, -1)
    if Hp > H or Wp > W:
        x = x[:, :H, :W, :].contiguous()
    return x


class SamBlock(nn.Module):
    def __init__(self, dim, heads, window, grid):
        super().__init__()
        self.norm1 = ops.LayerNorm(dim, eps=1e-6)
        self.attn = SamAttention(dim, heads, window if window else grid)
        self.norm2 = ops.LayerNorm(dim, eps=1e-6)
        self.mlp = SamMLP(dim, dim * 4)
        self.window = window

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        if self.window:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = _window_partition(x, self.window)
        x = self.attn(x)
        if self.window:
            x = _window_unpartition(x, self.window, pad_hw, (H, W))
        x = shortcut + x
        return x + self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = ops.Conv2d(3, dim, kernel_size=16, stride=16)

    def forward(self, x):
        return self.proj(x).permute(0, 2, 3, 1)


class SamEncoder(nn.Module):
    def __init__(self, dim=768, depth=12, heads=12, grid=64):
        super().__init__()
        self.patch_embed = PatchEmbed(dim)
        self.pos_embed = nn.Parameter(torch.empty(1, grid, grid, dim))
        self.blocks = nn.ModuleList(
            [SamBlock(dim, heads, 0 if i in SAM_GLOBAL_BLOCKS else SAM_WINDOW, grid) for i in range(depth)]
        )
        self.neck = nn.Sequential(
            ops.Conv2d(dim, 256, kernel_size=1, bias=False),
            LayerNorm2d(256),
            ops.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(256),
        )
        self.net_2 = ops.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False)
        self.net_3 = ops.Conv2d(512, 1024, kernel_size=3, stride=2, padding=1, bias=False)

    def forward(self, x):
        x = self.patch_embed(x)
        x = x + _interp_pos_sam(self.pos_embed, x.size(1))
        for block in self.blocks:
            x = block(x)
        x = self.neck(x.permute(0, 3, 1, 2))
        return self.net_3(self.net_2(x))


# ---------------------------------------------------------------- CLIP-L (fed SAM features)


def _interp_pos_clip(pos, tokens):
    dim = pos.size(-1)
    pos = pos.squeeze(0)
    cls, grid = pos[:1], pos[1:]
    src, tgt = int(math.sqrt(pos.shape[0] - 1)), int(math.sqrt(tokens))
    if src == tgt:
        return pos.unsqueeze(0)
    grid = grid.view(1, src, src, dim).permute(0, 3, 1, 2).contiguous().float()
    grid = F.interpolate(grid, size=(tgt, tgt), mode="bicubic", antialias=True, align_corners=False).to(pos.dtype)
    grid = grid.permute(0, 2, 3, 1).reshape(tgt * tgt, dim)
    return torch.cat([cls, grid], dim=0).view(1, tgt * tgt + 1, dim)


class ClipEmbeddings(nn.Module):
    def __init__(self, dim=1024, positions=257):
        super().__init__()
        self.class_embedding = nn.Parameter(torch.empty(dim))
        self.patch_embedding = ops.Conv2d(3, dim, kernel_size=14, stride=14, bias=False)  # unused: SAM features replace it
        self.position_embedding = ops.Embedding(positions, dim)

    def forward(self, patch_embeds):
        patch_embeds = patch_embeds.flatten(2).transpose(1, 2)
        cls = self.class_embedding.expand(patch_embeds.shape[0], 1, -1)
        x = torch.cat([cls, patch_embeds], dim=1)
        return x + _interp_pos_clip(self.position_embedding.weight.unsqueeze(0), x.size(1))


class ClipAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv_proj = ops.Linear(dim, dim * 3)
        self.out_proj = ops.Linear(dim, dim)

    def forward(self, x):
        b, n, _ = x.shape
        q, k, v = self.qkv_proj(x).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.out_proj(out.permute(0, 2, 1, 3).reshape(b, n, -1))


class ClipMLP(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = ops.Linear(dim, hidden)
        self.fc2 = ops.Linear(hidden, dim)

    def forward(self, x):
        # Upstream's quick_gelu is a TorchScript-fused kernel that evaluates in fp32 and rounds once.
        x = self.fc1(x)
        h = x.float()
        return self.fc2((h * torch.sigmoid(1.702 * h)).to(x.dtype))


class ClipBlock(nn.Module):
    def __init__(self, dim, heads, hidden):
        super().__init__()
        self.self_attn = ClipAttention(dim, heads)
        self.mlp = ClipMLP(dim, hidden)
        self.layer_norm1 = ops.LayerNorm(dim, eps=1e-5)
        self.layer_norm2 = ops.LayerNorm(dim, eps=1e-5)

    def forward(self, x):
        h = x + self.self_attn(self.layer_norm1(x))
        return h + self.mlp(self.layer_norm2(h))


class ClipTransformer(nn.Module):
    def __init__(self, dim, heads, hidden, depth):
        super().__init__()
        self.layers = nn.ModuleList([ClipBlock(dim, heads, hidden) for _ in range(depth)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class ClipEncoder(nn.Module):
    def __init__(self, dim=1024, heads=16, hidden=4096, depth=24):
        super().__init__()
        self.embeddings = ClipEmbeddings(dim)
        self.pre_layrnorm = ops.LayerNorm(dim, eps=1e-5)
        self.transformer = ClipTransformer(dim, heads, hidden, depth)

    def forward(self, sam_features):
        return self.transformer(self.pre_layrnorm(self.embeddings(sam_features)))


class Projector(nn.Module):
    def __init__(self, in_dim=2048, out_dim=1280):
        super().__init__()
        self.layers = ops.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.layers(x)


def encode_image(model, pixels):
    """pixels: (1, 3, S, S) normalised to [-1, 1]. Returns (tokens, 1280) image embeddings:
    a 2D grid with a newline embedding after every row, then the view separator."""
    sam = model.sam_model(pixels)
    clip = model.vision_model(sam)
    features = torch.cat((clip[:, 1:], sam.flatten(2).permute(0, 2, 1)), dim=-1)
    features = model.projector(features)
    _, hw, dim = features.shape
    side = int(hw ** 0.5)
    features = features.view(side, side, dim)
    features = torch.cat([features, model.image_newline[None, None, :].expand(side, 1, dim)], dim=1).view(-1, dim)
    return torch.cat([features, model.view_seperator[None, :]], dim=0)


def encode_image_tiled(model, global_pixels, local_patches, crop_ratio):
    """DeepSeek-OCR native dynamic tiling: encodes (N, 3, T, T) local crops + (1, 3, 2048, 2048) global view.
    crop_ratio = (w_crops, h_crops). Returns (local_tokens + global_tokens + 1, 1280) matching upstream
    modeling_unlimitedsvg.py exactly."""
    w_crops, h_crops = crop_ratio
    sam_g = model.sam_model(global_pixels)
    clip_g = model.vision_model(sam_g)
    g_feat = model.projector(torch.cat((clip_g[:, 1:], sam_g.flatten(2).permute(0, 2, 1)), dim=-1))
    _, hw_g, dim = g_feat.shape
    side_g = int(hw_g ** 0.5)
    g_feat = g_feat.view(side_g, side_g, dim)
    g_feat = torch.cat([g_feat, model.image_newline[None, None, :].expand(side_g, 1, dim)], dim=1).view(-1, dim)

    if local_patches is None or (w_crops == 1 and h_crops == 1):
        return torch.cat([g_feat, model.view_seperator[None, :]], dim=0)

    # Process local tiles (one by one or batched) to bound peak SAM global-attention VRAM
    l_chunks = []
    for i in range(local_patches.shape[0]):
        p = local_patches[i : i + 1]
        sam_l = model.sam_model(p)
        clip_l = model.vision_model(sam_l)
        l_chunks.append(model.projector(torch.cat((clip_l[:, 1:], sam_l.flatten(2).permute(0, 2, 1)), dim=-1)))
    l_feat = torch.cat(l_chunks, dim=0)
    _, hw_l, dim_l = l_feat.shape
    side_l = int(hw_l ** 0.5)
    l_feat = (
        l_feat.view(h_crops, w_crops, side_l, side_l, dim_l)
        .permute(0, 2, 1, 3, 4)
        .reshape(h_crops * side_l, w_crops * side_l, dim_l)
    )
    l_feat = torch.cat(
        [l_feat, model.image_newline[None, None, :].expand(h_crops * side_l, 1, dim_l)], dim=1
    ).view(-1, dim_l)
    return torch.cat([l_feat, g_feat, model.view_seperator[None, :]], dim=0)
