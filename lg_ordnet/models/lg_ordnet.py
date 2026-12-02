"""Full LG-OrdNet model: M1 encoder -> M2/M3 lesion decoder with boundary head -> M4 lesion tokens ->
M5 lesion-relation transformer -> M6 CORN head, plus a per-quadrant haemorrhage count head (4-2-1 rule)."""
from __future__ import annotations

import torch
import torch.nn as nn

from ..data.common import CLASSES
from .anatomy import anatomical_frame, quadrant_masks
from .decoder import LesionDecoder
from .encoder import build_encoder
from .lesion_tokens import LesionRelationTransformer, QuadrantLesionTokens
from .ordinal import CORNHead


class LGOrdNet(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        m = cfg
        self.encoder = build_encoder(m.get("encoder", {}))
        ch = self.encoder.channels
        self.decoder = LesionDecoder(ch, tuple(m.get("dec_ch", (256, 128, 64))), n_classes=len(CLASSES),
                                     n_edges=4, use_boundary=m.get("boundary_head", True))
        d = m.get("token_dim", 256)
        self.pooling = m.get("pooling", "lesion_quadrant")   # lesion_quadrant | lesion_global | gap
        self.quadrant_mode = m.get("quadrants", "anatomical")    # anatomical | image  (ablation)
        self.tokens = QuadrantLesionTokens(ch[2], d, m.get("gamma", 2.0))
        self.count_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))   # log(1 + HE count)
        self.od_idx, self.fv_idx = CLASSES.index("OD"), CLASSES.index("FV")
        self.relation = LesionRelationTransformer(d, m.get("rel_layers", 2), m.get("rel_heads", 4), m.get("dropout", 0.1))
        self.gap_proj = nn.Sequential(nn.Conv2d(ch[2], d, 1), nn.GELU()) if self.pooling == "gap" else None
        self.head_type = m.get("head", "corn")             # corn | softmax (ablation C2a)
        self.head = CORNHead(d, 5, m.get("dropout", 0.1)) if self.head_type == "corn" else \
            nn.Sequential(nn.Dropout(m.get("dropout", 0.1)), nn.Linear(d, 5))
        self.detach_maps = m.get("detach_lesion_maps", False)

    def grading_parameters(self):
        mods = [self.tokens, self.relation, self.head, self.count_head] + ([self.gap_proj] if self.gap_proj is not None else [])
        return [p for mod in mods for p in mod.parameters()]

    def forward(self, x, with_grade: bool = True):
        feats = self.encoder(x)
        seg, edge = self.decoder(feats, x.shape[-2:])
        out = {"seg": seg, "edge": edge}
        if not with_grade:
            return out
        if self.pooling == "gap":                         # ablation: no lesion guidance
            emb = self.gap_proj(feats[2]).mean((2, 3))
            out.update(self._head(emb))
            return out
        probs = torch.sigmoid(seg[:, :4])
        if self.detach_maps:
            probs = probs.detach()
        frame = anatomical_frame(torch.sigmoid(seg[:, self.od_idx]), torch.sigmoid(seg[:, self.fv_idx]),
                                 mode=self.quadrant_mode)
        B = x.shape[0]
        if self.pooling == "lesion_quadrant":
            quad_fn = lambda h, w: quadrant_masks(frame, h, w)            # noqa: E731
        else:                                                              # ablation: no quadrants
            quad_fn = lambda h, w: torch.ones(B, 4, h, w, device=x.device)  # noqa: E731
        tok, glob, stats = self.tokens(feats[2], probs, quad_fn)          # tok: B,4 lesions,4 quadrants,D
        he_log = self.count_head(tok[:, 1]).squeeze(-1)                    # B,4  (HE = lesion index 1)
        emb, attn = self.relation(tok.flatten(1, 2), glob)
        out.update(self._head(emb))
        out.update({"evidence": attn, "stats": stats, "he_count_log": he_log, "fovea": frame["fovea"],
                    "axis_u": frame["u"], "axis_v": frame["v"], "frame_mode": frame["mode"]})
        return out

    def _head(self, emb):
        if self.head_type == "corn":
            return {"ord": self.head(emb)}
        cls = self.head(emb)
        # express softmax probabilities as CORN-style conditional logits so evaluation code is shared
        p = torch.softmax(cls.float(), 1)
        surv = torch.flip(torch.cumsum(torch.flip(p, [1]), 1), [1])        # S_k = P(y >= k)
        cond = (surv[:, 1:] / surv[:, :-1].clamp_min(1e-6)).clamp(1e-6, 1 - 1e-6)
        return {"cls": cls, "ord": torch.log(cond) - torch.log1p(-cond)}


def enable_mc_dropout(model: nn.Module):
    """Put only dropout layers in train mode (MC-dropout at inference)."""
    model.eval()
    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            mod.train()
    for mod in model.modules():   # dropout inside nn.MultiheadAttention follows module.training
        if isinstance(mod, nn.MultiheadAttention):
            mod.train()
