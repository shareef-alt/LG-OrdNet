"""M4 quadrant-aware lesion tokens and M5 lesion-relation transformer (the two new modules)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

N_LES, N_QUAD, N_STATS = 4, 4, 3


class QuadrantLesionTokens(nn.Module):
    """For lesion k and anatomical quadrant q (SN, ST, IN, IT; see anatomy.py):
        z_kq = sum_{x in q} P~_k(x)^gamma F(x) / (sum_{x in q} P~_k(x)^gamma + eps)
    concatenated with burden statistics (area fraction, max probability, log soft count) and projected to D.
    Quadrant masks are passed in per image, so the split follows the optic disc - fovea axis."""

    def __init__(self, in_ch: int, d: int = 256, gamma: float = 2.0, eps: float = 1e-3, stats_res: int = 256):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(in_ch, d, 1, bias=False), nn.GroupNorm(8, d), nn.GELU())
        self.tok = nn.Sequential(nn.Linear(d + N_STATS, d), nn.LayerNorm(d))
        self.gamma, self.eps, self.stats_res = gamma, eps, stats_res

    def forward(self, feat: torch.Tensor, probs: torch.Tensor, quad_fn):
        """feat: (B,C,h,w) stage-3 features; probs: (B,4,H,W) lesion probabilities;
        quad_fn(h, w) -> (B,4,h,w) quadrant masks on any grid (all ones for the no-quadrant ablation)."""
        f = self.proj(feat)                                                    # B,D,h,w
        h, w = f.shape[-2:]
        p_grid = F.adaptive_max_pool2d(probs.float(), (h, w)).clamp(0, 1) ** self.gamma   # max keeps tiny MAs
        q = quad_fn(h, w)                                                      # B,4,h,w
        wts = p_grid[:, :, None] * q[:, None]                                  # B,4 lesions,4 quadrants,h,w
        num = torch.einsum("bkqhw,bdhw->bkqd", wts.to(f.dtype), f)
        z = num / (wts.sum((-1, -2))[..., None].to(f.dtype) + self.eps)         # B,4,4,D
        # burden statistics on a stats_res grid (area from average pooling, peak from max pooling)
        H, W = probs.shape[-2:]
        S = min(self.stats_res, H)
        pa = F.adaptive_avg_pool2d(probs.float(), S)[:, :, None]                # B,4,1,S,S
        pm = F.adaptive_max_pool2d(probs.float(), S)[:, :, None]
        qs = quad_fn(S, S)[:, None]                                            # B,1,4,S,S
        qn = qs.sum((-1, -2)).clamp_min(1.0)                                   # pixels per quadrant on the grid
        area = (pa * qs).sum((-1, -2)) / qn                                    # B,4,4
        mx = (pm * qs).amax((-1, -2))
        npx = qn / (S * S) * (H * W)                                           # quadrant size in full-res pixels
        cnt = torch.log1p(area * npx) / torch.log1p(npx)
        stats = torch.stack([area, mx, cnt], -1)                               # B,4,4,3
        tokens = self.tok(torch.cat([z, stats.to(z.dtype)], -1))               # B,4,4,D
        glob = f.mean((2, 3))
        return tokens, glob, stats


class Block(nn.Module):
    def __init__(self, d, heads, drop):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d), nn.Dropout(drop))
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        h = self.n1(x)
        a, w = self.attn(h, h, h, need_weights=True, average_attn_weights=True)
        x = x + self.drop(a)
        return x + self.mlp(self.n2(x)), w


class LesionRelationTransformer(nn.Module):
    """M5: [CLS] + global token + 16 lesion-quadrant tokens -> 2 pre-norm transformer blocks -> CLS embedding.
    The learned position embedding plays the role of lesion-type + quadrant embeddings."""

    def __init__(self, d: int = 256, layers: int = 2, heads: int = 4, drop: float = 0.1, n_tokens: int = 16):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, n_tokens + 2, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.blocks = nn.ModuleList([Block(d, heads, drop) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)

    def forward(self, tokens, glob):
        x = torch.cat([self.cls.expand(tokens.shape[0], -1, -1), glob[:, None], tokens], 1) + self.pos
        w = None
        for b in self.blocks:
            x, w = b(x)
        cls_attn = w[:, 0, 2:].reshape(-1, 4, 4)          # last layer: CLS -> lesion(4) x quadrant(4: SN, ST, IN, IT)
        return self.norm(x[:, 0]), cls_attn
