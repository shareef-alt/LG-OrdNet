"""M2 lesion decoder (U-Net with attention gates) and M3 boundary head with gated fusion."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn(i, o, k=3):
    # GroupNorm instead of BatchNorm: per-GPU batches are tiny (2 images at 1024 px)
    return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2, bias=False), nn.GroupNorm(8, o), nn.ReLU(inplace=True))


class AttentionGate(nn.Module):
    """Additive attention gate (Oktay et al.): the coarser decoder signal re-weights the skip features."""

    def __init__(self, skip_ch, gate_ch, inter):
        super().__init__()
        self.ws = nn.Conv2d(skip_ch, inter, 1, bias=False)
        self.wg = nn.Conv2d(gate_ch, inter, 1, bias=True)
        self.psi = nn.Sequential(nn.ReLU(inplace=True), nn.Conv2d(inter, 1, 1), nn.Sigmoid())

    def forward(self, skip, gate):
        return skip * self.psi(self.ws(skip) + self.wg(gate))


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.gate = AttentionGate(skip_ch, in_ch, max(skip_ch // 2, 16))
        self.conv = nn.Sequential(conv_bn(in_ch + skip_ch, out_ch), conv_bn(out_ch, out_ch))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, self.gate(skip, x)], 1))


class BoundaryHead(nn.Module):
    """M3: predicts lesion edges from 1/4-scale decoder features and gates them back in."""

    def __init__(self, ch, n_edges=4, mid=32):
        super().__init__()
        self.feat = nn.Sequential(conv_bn(ch, mid), conv_bn(mid, mid))
        self.out = nn.Conv2d(mid, n_edges, 1)
        self.gate = nn.Sequential(nn.Conv2d(mid, ch, 1), nn.Sigmoid())

    def forward(self, d):
        b = self.feat(d)
        return d * (1 + self.gate(b)), self.out(b)


class LesionDecoder(nn.Module):
    def __init__(self, enc_ch, dec_ch=(256, 128, 64), n_classes=6, n_edges=4, use_boundary=True):
        super().__init__()
        c1, c2, c3, c4 = enc_ch
        self.center = conv_bn(c4, dec_ch[0])
        self.up3 = UpBlock(dec_ch[0], c3, dec_ch[0])
        self.up2 = UpBlock(dec_ch[0], c2, dec_ch[1])
        self.up1 = UpBlock(dec_ch[1], c1, dec_ch[2])
        self.use_boundary = use_boundary
        self.boundary = BoundaryHead(dec_ch[2], n_edges) if use_boundary else None
        self.final = nn.Sequential(conv_bn(dec_ch[2], 32), conv_bn(32, 32))
        self.head = nn.Conv2d(32, n_classes, 1)

    def forward(self, feats, out_size):
        f1, f2, f3, f4 = feats
        d = self.center(f4)
        d = self.up3(d, f3)
        d = self.up2(d, f2)
        d = self.up1(d, f1)                      # stride 4
        edge = None
        if self.boundary is not None:
            d, edge = self.boundary(d)
            edge = F.interpolate(edge, size=out_size, mode="bilinear", align_corners=False)
        d = F.interpolate(d, scale_factor=2, mode="bilinear", align_corners=False)   # stride 2
        seg = self.head(self.final(d))
        seg = F.interpolate(seg, size=out_size, mode="bilinear", align_corners=False)
        return seg, edge
