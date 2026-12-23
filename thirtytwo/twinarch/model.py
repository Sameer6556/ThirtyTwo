"""TwinArch: contralateral-aware dental arch reasoning for tooth-level diagnosis.

One X-ray = one set of teeth. Every tooth crop is encoded ONCE by a small CNN. Crops from the
image-right side (quadrants 2 and 3) are mirrored before encoding, so a tooth and its contralateral
twin (16<->26, 36<->46, ...) end up in the same orientation and their features can be compared
directly. Then:

  single : head(f_i + FDI_i)                                  no context (plain crop classifier)
  twin   : head([f_i + FDI_i, |f_i - f_twin|, has_twin])      pairwise asymmetry only
  arch   : relation-biased transformer over all teeth          arch context, no explicit asymmetry
  full   : arch + asymmetry token input + asymmetry in head    OURS

The transformer's attention gets a learned bias per tooth relation (self, twin, neighbour,
antagonist, same quadrant, other), so anatomy is built into the attention instead of being learned
from scratch on 705 X-rays.
"""

import math

import torch
import torch.nn as nn

from .constants import N_REL


class RelAttention(nn.Module):
    def __init__(self, dim, heads, drop=0.1):
        super().__init__()
        self.h, self.dh = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.rel_bias = nn.Embedding(N_REL, heads)
        nn.init.zeros_(self.rel_bias.weight)
        self.drop = nn.Dropout(drop)

    def forward(self, x, rel, mask):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)
        att = att + self.rel_bias(rel).permute(0, 3, 1, 2).to(att.dtype)
        att = att.masked_fill(~mask[:, None, None, :], torch.finfo(att.dtype).min)
        att = self.drop(att.softmax(-1))
        return self.proj((att @ v).transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, dim, heads, drop=0.1):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = RelAttention(dim, heads, drop)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * dim, dim))
        for lin in (self.attn.proj, self.mlp[-1]):   # block starts as identity
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, x, rel, mask):
        x = x + self.attn(self.n1(x), rel, mask)
        return x + self.mlp(self.n2(x))


def make_head(in_d, n_cls, drop, zero_last=False):
    head = nn.Sequential(nn.LayerNorm(in_d), nn.Dropout(drop), nn.Linear(in_d, 256), nn.GELU(),
                         nn.Dropout(drop), nn.Linear(256, n_cls))
    if zero_last:
        nn.init.zeros_(head[-1].weight)
        nn.init.zeros_(head[-1].bias)
    return head


class TwinArch(nn.Module):
    def __init__(self, backbone, variant, pretrained=True, dim=256, layers=2, heads=4, n_cls=4, drop=0.2,
                 drop_path=0.0, box_src='token'):
        super().__init__()
        import timm
        self.variant = variant
        self.enc = timm.create_model(backbone, pretrained=pretrained, num_classes=0, in_chans=1,
                                     drop_path_rate=drop_path)
        self.pad_to = 16   # encoder always sees 16, 32, 48 or 64 crops, so GPU kernels are set up once
        self.proj = nn.Sequential(nn.Linear(self.enc.num_features, dim), nn.LayerNorm(dim))
        self.fdi = nn.Embedding(32, dim)
        nn.init.normal_(self.fdi.weight, std=0.02)
        use_diff = variant in ('twin', 'full')
        if use_diff:
            self.missing = nn.Parameter(torch.zeros(dim))
        if variant == 'full':
            self.diff_in = nn.Linear(dim + 1, dim)
            nn.init.zeros_(self.diff_in.weight)
            nn.init.zeros_(self.diff_in.bias)
        if variant in ('arch', 'full'):
            self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(layers)])
            self.norm = nn.LayerNorm(dim)
        self.head = make_head(dim, n_cls, drop)
        self.n_cls = n_cls
        # learned boxes: edge offsets per disease, read off the tooth features WITHOUT changing them (detached),
        # so the diagnosis is trained exactly as without boxes. 'token' reads the pooled tooth token, 'map' the
        # encoder's spatial feature map (where in the crop things are), 'both' trains the two side by side.
        self.box_src = box_src
        self.box_head = self.box_map = None
        if box_src in ('token', 'both'):
            self.box_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 256), nn.GELU(), nn.Linear(256, n_cls * 4))
            nn.init.zeros_(self.box_head[-1].weight)
            nn.init.zeros_(self.box_head[-1].bias)
        if box_src in ('map', 'both'):
            C = self.enc.num_features
            self.box_reduce = nn.Sequential(nn.Conv2d(C, 64, 1), nn.GELU(), nn.AdaptiveAvgPool2d((6, 4)), nn.Flatten())
            m_in = 64 * 6 * 4 + dim
            self.box_map = nn.Sequential(nn.LayerNorm(m_in), nn.Linear(m_in, 256), nn.GELU(), nn.Linear(256, n_cls * 4))
            nn.init.zeros_(self.box_map[-1].weight)
            nn.init.zeros_(self.box_map[-1].bias)
        if use_diff:   # asymmetry evidence is added on top of the crop evidence, starting at zero
            self.head_asym = make_head(dim + 1, n_cls, drop, zero_last=True)

    def forward(self, x, fdi, twin, rel, mask):
        B, T = mask.shape
        xs = x[mask]                                           # each tooth encoded once
        n = xs.shape[0]
        pad = (-n) % self.pad_to if self.pad_to > 1 else 0
        if pad:   # blank crops; ConvNeXt has no batch statistics, so they do not touch real teeth
            xs = torch.cat([xs, xs.new_zeros((pad,) + tuple(xs.shape[1:]))], 0)
        fm = self.enc.forward_features(xs)                      # [n(+pad), C, h, w]
        f = self.proj(self.enc.forward_head(fm, pre_logits=True)[:n])
        P = f.new_zeros(B, T, f.shape[-1])
        P[mask] = f
        tok = P + self.fdi(fdi).to(P.dtype)
        if self.variant in ('twin', 'full'):
            idx = twin.clamp(min=0).unsqueeze(-1).expand(-1, -1, P.shape[-1])
            has = (twin >= 0).to(P.dtype).unsqueeze(-1)
            diff = has * (P - torch.gather(P, 1, idx)).abs() + (1 - has) * self.missing.to(P.dtype)
            asym = torch.cat([diff, has], -1)
        if self.variant == 'full':
            tok = tok + self.diff_in(asym)
        if self.variant in ('arch', 'full'):
            for blk in self.blocks:
                tok = blk(tok, rel, mask)
            tok = self.norm(tok)
        out = self.head(tok)
        if self.variant in ('twin', 'full'):
            out = out + self.head_asym(asym)
        # detach: in v4 the box loss trained the encoder too and pulled the diagnosis down (AP50 64 -> 56)
        boxes = {}
        if self.box_head is not None:
            boxes['token'] = self.box_head(tok.detach()).view(B, T, self.n_cls, 4)
        if self.box_map is not None:
            sp = self.box_reduce(fm[:n].detach())
            S = sp.new_zeros(B, T, sp.shape[-1])
            S[mask] = sp
            boxes['map'] = self.box_map(torch.cat([S, tok.detach()], -1)).view(B, T, self.n_cls, 4)
        return out, boxes                                       # [B, T, 4], {source: [B, T, 4, 4]}
