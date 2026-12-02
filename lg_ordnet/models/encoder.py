"""M1 encoder: a hierarchical CNN (ConvNeXt) or a plain ViT (RETFound / DINOv2) with a simple feature pyramid.

Both return four feature maps at strides 4, 8, 16, 32 and expose `.channels`.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class CNNEncoder(nn.Module):
    def __init__(self, name: str = "convnext_small.fb_in22k", pretrained: bool = True, grad_ckpt: bool = False):
        super().__init__()
        self.body = timm.create_model(name, pretrained=pretrained, features_only=True, out_indices=(0, 1, 2, 3))
        self.channels = self.body.feature_info.channels()
        if grad_ckpt and hasattr(self.body, "set_grad_checkpointing"):
            self.body.set_grad_checkpointing(True)

    def forward(self, x):
        return self.body(x)


class ViTEncoder(nn.Module):
    """ViT + simple feature pyramid (ViTDet style).

    name: timm id, e.g. "vit_large_patch14_dinov2.lvd142m" (RETFound-DINOv2 shares this architecture)
    checkpoint: optional path to RETFound weights (state dict under "model", "teacher" or top level).
    """

    def __init__(self, name: str = "vit_large_patch14_dinov2.lvd142m", pretrained: bool = True,
                 checkpoint: str | None = None, img_size: int = 518, out_ch: int = 256, grad_ckpt: bool = False):
        super().__init__()
        self.vit = timm.create_model(name, pretrained=pretrained and checkpoint is None, num_classes=0,
                                     img_size=img_size, dynamic_img_size=True)
        if checkpoint:
            sd = torch.load(checkpoint, map_location="cpu", weights_only=False)
            for k in ("model", "teacher", "state_dict"):
                if isinstance(sd, dict) and k in sd:
                    sd = sd[k]
            sd = {k.replace("backbone.", "").replace("module.", ""): v for k, v in sd.items()}
            msg = self.vit.load_state_dict(sd, strict=False)
            print(f"[ViTEncoder] loaded {checkpoint}: missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)}")
        if grad_ckpt:
            self.vit.set_grad_checkpointing(True)
        d = self.vit.embed_dim
        self.patch = self.vit.patch_embed.patch_size[0]
        self.p4 = nn.Sequential(nn.ConvTranspose2d(d, d // 2, 2, 2), nn.GroupNorm(32, d // 2), nn.GELU(),
                                nn.ConvTranspose2d(d // 2, out_ch, 2, 2))
        self.p8 = nn.ConvTranspose2d(d, out_ch, 2, 2)
        self.p16 = nn.Conv2d(d, out_ch, 1)
        self.p32 = nn.Sequential(nn.MaxPool2d(2), nn.Conv2d(d, out_ch, 1))
        self.channels = [out_ch] * 4

    def forward(self, x):
        H, W = x.shape[-2:]
        t = self.vit.forward_features(x)
        t = t[:, self.vit.num_prefix_tokens:]
        gh, gw = H // self.patch, W // self.patch
        f = t.transpose(1, 2).reshape(t.shape[0], -1, gh, gw)
        outs = [self.p4(f), self.p8(f), self.p16(f), self.p32(f)]
        sizes = [(H // s, W // s) for s in (4, 8, 16, 32)]
        return [o if o.shape[-2:] == s else F.interpolate(o, size=s, mode="bilinear", align_corners=False)
                for o, s in zip(outs, sizes)]


def build_encoder(cfg: dict) -> nn.Module:
    kind = cfg.get("type", "cnn")
    if kind == "cnn":
        return CNNEncoder(cfg.get("name", "convnext_small.fb_in22k"), cfg.get("pretrained", True),
                          cfg.get("grad_ckpt", False))
    if kind == "vit":
        return ViTEncoder(cfg.get("name", "vit_large_patch14_dinov2.lvd142m"), cfg.get("pretrained", True),
                          cfg.get("checkpoint"), cfg.get("img_size", 518), cfg.get("out_ch", 256),
                          cfg.get("grad_ckpt", False))
    raise ValueError(kind)
