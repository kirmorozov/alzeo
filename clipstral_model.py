#!/usr/bin/env python3
"""Clipstral, Mistral's Multimodal Embed 1B (mistralai/Mistral-Multimodal-Embed-1B, Apache-2.0), text and images, in plain torch.

Two towers that give one 1,024-dimensional space, each vector of norm 1:
  text    14 causal layers, 1,792 wide, the last hidden state at the end-of-sequence token, a linear projection;
  images  a 24-layer ViT on 14-pixel patches, 2D rotary positions, a 2x2 patch merge, a max over the tokens, a linear
          projection. Sides are multiples of 28 pixels, so any aspect ratio and size go in as they are.

Written for this lane from the model's configuration, its weights' names and shapes, and its published description; the
weights are read, the repository's own Python is never run by this lane. Its vectors are the published code's, which
wrote clipstral-reference.json once, in a container with no network (docs/clipstral-lane.md): vectors-check.py compares.
The published model also encodes videos; this lane does not, yet.
"""
import torch
import torch.nn.functional as F
from torch import nn

from cpu_layers import Linear, RMSNorm, SwiGLU, unit, weights

DIM = 1024                 # the width of the shared space
TEXT = {"vocab": 131072, "width": 1792, "layers": 14, "heads": 14, "ffn": 4864, "theta": 1_000_000.0, "eps": 1e-5}
VISION = {"width": 1024, "layers": 24, "heads": 8, "ffn": 4096, "theta": 10_000.0, "eps": 1e-5}
HEAD = 128                 # both towers: 128 values a head
PATCH = 14
GRID = 28                  # a side is a multiple of this: a 2x2 block of patches is merged into one token
EOS = 2                    # the token the text tower reads the sentence's vector at
BAND = 1024                # rows of an image resized at once
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(self, name, Linear(width, width, bias=False))

    def forward(self, x, turn, mask=None, causal=False):
        b, n, _ = x.shape
        q, k, v = (p(x).view(b, n, self.heads, HEAD) for p in (self.q_proj, self.k_proj, self.v_proj))
        q, k = rotate(q, turn), rotate(k, turn)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask,
                                             is_causal=causal and mask is None)
        return self.o_proj(out.transpose(1, 2).reshape(b, n, self.heads * HEAD))


class Block(nn.Module):
    def __init__(self, width, heads, ffn, eps):
        super().__init__()
        self.input_layernorm = RMSNorm(width, eps)
        self.self_attn = Attention(width, heads)
        self.post_attention_layernorm = RMSNorm(width, eps)
        self.mlp = SwiGLU(width, ffn)

    def forward(self, x, turn, mask=None, causal=False):
        x = x + self.self_attn(self.input_layernorm(x), turn, mask, causal)
        return x + self.mlp(self.post_attention_layernorm(x))


def rotate(x, turn):
    """A rotary position: each pair of neighbouring values turned by its angle, in float32, the result in x's type."""
    z = torch.view_as_complex(x.float().reshape(*x.shape[:-1], HEAD // 2, 2))
    return torch.view_as_real(z * turn).flatten(3).type_as(x)


def turns_1d(n, theta, device):
    rate = 1.0 / theta ** (torch.arange(0, HEAD, 2, device=device, dtype=torch.float32) / HEAD)
    angle = torch.outer(torch.arange(n, device=device, dtype=torch.float32), rate)
    return torch.polar(torch.ones_like(angle), angle).view(1, n, 1, HEAD // 2)


def turns_2d(rows, cols, theta, device):
    """Rows outer, columns inner: the even rates turn by the row, the odd ones by the column."""
    rate = 1.0 / theta ** (torch.arange(0, HEAD, 2, device=device, dtype=torch.float32) / HEAD)
    r = torch.outer(torch.arange(rows, device=device, dtype=torch.float32), rate[0::2])
    c = torch.outer(torch.arange(cols, device=device, dtype=torch.float32), rate[1::2])
    angle = torch.cat([r[:, None, :].expand(rows, cols, -1), c[None, :, :].expand(rows, cols, -1)], dim=-1)
    return torch.polar(torch.ones_like(angle), angle).reshape(1, rows * cols, 1, HEAD // 2)


class TextTower(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(TEXT["vocab"], TEXT["width"])
        self.layers = nn.ModuleList(Block(TEXT["width"], TEXT["heads"], TEXT["ffn"], TEXT["eps"]) for _ in range(TEXT["layers"]))
        self.norm = RMSNorm(TEXT["width"], TEXT["eps"])
        self.text_projection = Linear(TEXT["width"], DIM, bias=False)

    def forward(self, ids, keep, between=None):
        """ids (batch, length); keep, the same shape, True where a token is not padding. Each row holds the end token.
        between, when given, is called after each layer: what a caller has to do meanwhile."""
        b, n = ids.shape
        x = self.embed_tokens(ids)
        turn = turns_1d(n, TEXT["theta"], x.device)
        causal = torch.ones(n, n, dtype=torch.bool, device=x.device).tril()
        mask = causal[None, None] & keep[:, None, None, :]
        for layer in self.layers:
            x = layer(x, turn, mask, True)
            if between:
                between()
        x = self.norm(x)
        at_end = (ids == EOS).int().argmax(dim=-1)
        if not bool((ids == EOS).any(dim=-1).all()):
            raise ValueError("a text has no end-of-sequence token: the text tower reads its vector there")
        return unit(self.text_projection(x[torch.arange(b, device=x.device), at_end]))


class VisionTower(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_conv = nn.Conv2d(3, VISION["width"], PATCH, PATCH, bias=False)
        self.ln_pre = RMSNorm(VISION["width"], VISION["eps"])
        self.layers = nn.ModuleList(Block(VISION["width"], VISION["heads"], VISION["ffn"], VISION["eps"]) for _ in range(VISION["layers"]))
        self.pre_mm_projector_norm = RMSNorm(VISION["width"], VISION["eps"])
        self.patch_merger = PatchMerger()
        self.contrastive_pre_norm = RMSNorm(VISION["width"], VISION["eps"])
        self.visual_projection = Linear(VISION["width"], DIM, bias=False)

    def forward(self, pixels, between=None):
        """pixels (batch, 3, height, width), normalized, both sides multiples of 28; between as the text tower's."""
        x = self.patch_conv(pixels)
        rows, cols = x.shape[-2:]
        x = self.ln_pre(x.flatten(2).transpose(1, 2))
        turn = turns_2d(rows, cols, VISION["theta"], x.device)
        for layer in self.layers:
            x = layer(x, turn)
            if between:
                between()
        x = self.patch_merger(self.pre_mm_projector_norm(x), rows, cols)
        return unit(self.visual_projection(self.contrastive_pre_norm(x).amax(dim=1)))


class PatchMerger(nn.Module):
    """Four neighbouring patches become one token: their values side by side, through a linear layer."""

    def __init__(self):
        super().__init__()
        self.merging_layer = Linear(4 * VISION["width"], VISION["width"], bias=False)

    def forward(self, x, rows, cols):
        b, _, width = x.shape
        grid = x.view(b, rows, cols, width).permute(0, 3, 1, 2)
        # F.unfold writes each value of the width as its four cells in a row, one value after another: the order the
        # merge's weights were trained on
        blocks = F.unfold(grid, 2, stride=2).transpose(1, 2)
        return self.merging_layer(blocks)


class Clipstral(nn.Module):
    def __init__(self):
        super().__init__()
        self.text_model = TextTower()
        self.vision_model = VisionTower()

    @classmethod
    def load(cls, folder, dtype=torch.float32, device="cpu"):
        """The model, its weights read from folder/model.safetensors (the video encoder's are left there)."""
        with torch.device("meta"):
            model = cls()
        return weights(folder, model, dtype).to(device)

    @torch.inference_mode()
    def texts(self, ids, keep, between=None):
        return self.text_model(ids, keep, between)

    @torch.inference_mode()
    def images(self, pixels, between=None):
        """Vectors of images already normalized, one tensor each: those of one size go through together, the order is kept."""
        groups = {}
        for i, p in enumerate(pixels):
            groups.setdefault(tuple(p.shape), []).append(i)
        out = [None] * len(pixels)
        for idx in groups.values():
            vectors = self.vision_model(torch.stack([pixels[i] for i in idx]), between)
            for i, v in zip(idx, vectors):
                out[i] = v
        return torch.stack(out)


# -- pictures in, pixels out -----------------------------------------------------------------------------------------------
def covering(n, m):
    """The (m, n) weights that make n samples m, m <= n: each new one the mean of what it covers, by the length covered.
    A sliver under a thousandth of a sample counts for nothing, as in the resize the model was trained on."""
    step = 1 / (m / n)
    start = (torch.arange(m, dtype=torch.float64) * step)[:, None]
    stop = (start + step).clamp(max=n)
    at = start.floor() + torch.arange(int(step) + 2, dtype=torch.float64)      # the samples each new one may cover
    cover = (torch.minimum(stop, at + 1) - torch.maximum(start, at)).clamp(min=0)
    cover = cover.masked_fill((cover <= 1e-3) | (at >= n), 0) / (stop - start)
    return torch.zeros(m, n).scatter_add_(1, at.clamp(max=n - 1).long(), cover.float())


def between(n, m):
    """The (m, n) weights of the same resize when a side grows: two neighbours, the second for what of the new sample's
    cell lies past the first."""
    at = torch.arange(m, dtype=torch.float64)
    grow = m / n                                  # and its inverse, as OpenCV has them: n / m rounds to the other side of some integers
    low = (at * (1 / grow)).floor()
    share = ((at + 1) - (low + 1) * grow).float()
    share = torch.where(share <= 0, torch.zeros_like(share), share - share.floor())
    low = low.long()
    share[low >= n - 1] = 0
    low = low.clamp(max=n - 1)
    out = torch.zeros(m, n)
    out[torch.arange(m), low] = 1 - share
    out[torch.arange(m), (low + 1).clamp(max=n - 1)] += share
    return out


def sides(w, h, longest=448):
    """The sides an image is given: its longest at `longest`, its proportions kept, both rounded up to multiples of 28."""
    scale = longest / max(w, h)
    return tuple(((max(round(side * scale), 1) - 1) // GRID + 1) * GRID for side in (w, h))


def fit(image, longest=448):
    """A PIL image as the model takes it: resized by area (what training used), normalized. (3, height, width), float32."""
    w, h = image.size
    new_w, new_h = sides(w, h, longest)
    flat = torch.frombuffer(bytearray(image.convert("RGB").tobytes()), dtype=torch.uint8).view(h, w * 3)
    weights = covering if new_w <= w and new_h <= h else between
    down, rows = weights(h, new_h), torch.zeros(new_h, w * 3)
    for a in range(0, h, BAND):                  # a band at a time: 12 bytes a pixel as floats, 600 MB of a large image
        rows += down[:, a:a + BAND] @ (flat[a:a + BAND].float() / 255)
    rows = rows.view(new_h, w, 3).permute(2, 0, 1)
    pixels = rows @ weights(w, new_w).T
    mean, std = (torch.tensor(v).view(3, 1, 1) for v in (MEAN, STD))
    return ((pixels - mean) / std).contiguous()
