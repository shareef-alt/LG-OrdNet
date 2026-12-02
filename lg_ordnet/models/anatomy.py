"""Anatomical reference frame from the predicted optic disc (OD) and fovea (FV) maps, and ETDRS-style quadrants.

Quadrants are cut by the OD-fovea axis and its perpendicular through the fovea:
    nasal    = the OD side of the perpendicular line,  temporal = the other side
    superior = the side of the OD-fovea axis that points up in a standard (unflipped) photograph
Order used everywhere:  0 = SN (superior-nasal), 1 = ST (superior-temporal), 2 = IN (inferior-nasal), 3 = IT (inferior-temporal)

Fallbacks, per image:
    mode 2  fovea and OD both found          -> full anatomical frame
    mode 1  only OD found (or the fovea fails the 1.5-4 disc-diameter distance check)
                                             -> fovea placed `dd_ratio` disc diameters from the OD towards the image centre
            only fovea found                 -> fovea used with a horizontal axis
    mode 0  neither found (or ablation)      -> fovea = image centre, horizontal axis (= plain image quadrants)
All geometry is computed without gradients: it decides *where* to pool, the lesion maps decide *what* is pooled.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

QUADRANTS = ["SN", "ST", "IN", "IT"]


def _grid(h, w, device):
    ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h
    xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w
    return ys.view(h, 1).expand(h, w), xs.view(1, w).expand(h, w)


@torch.no_grad()
def soft_centroid(prob: torch.Tensor, rel_thr: float = 0.5):
    """prob (B,H,W) in [0,1] -> centre (B,2) as normalised (x, y), peak value (B,), area fraction of prob>0.5 (B,)."""
    B, H, W = prob.shape
    peak = prob.flatten(1).max(1).values
    w = prob * (prob >= rel_thr * peak.view(B, 1, 1)).float()
    ys, xs = _grid(H, W, prob.device)
    s = w.sum((1, 2)).clamp_min(1e-6)
    c = torch.stack([(w * xs).sum((1, 2)) / s, (w * ys).sum((1, 2)) / s], 1)
    area = (prob > 0.5).float().mean((1, 2))
    return c, peak, area


@torch.no_grad()
def anatomical_frame(od_prob, fv_prob, conf_thr: float = 0.5, dd_ratio: float = 2.5, mode: str = "anatomical"):
    """od_prob, fv_prob: (B,H,W). Returns dict(fovea (B,2), u (B,2) unit vector fovea->OD (nasal), v (B,2) superior, mode (B,))."""
    B = od_prob.shape[0]
    dev = od_prob.device
    centre = torch.full((B, 2), 0.5, device=dev)
    horiz = torch.tensor([1.0, 0.0], device=dev).expand(B, 2)
    if mode == "image":
        u = horiz.clone()
        return {"fovea": centre, "u": u, "v": _superior(u), "mode": torch.zeros(B, device=dev)}
    od_s = F.adaptive_avg_pool2d(od_prob.float()[:, None], 128)[:, 0] if od_prob.shape[-1] > 128 else od_prob.float()
    fv_s = F.adaptive_avg_pool2d(fv_prob.float()[:, None], 128)[:, 0] if fv_prob.shape[-1] > 128 else fv_prob.float()
    od_c, od_conf, od_area = soft_centroid(od_s)
    fv_c, fv_conf, fv_area = soft_centroid(fv_s)
    # trust a detection only if it is confident AND compact (an untrained or failed map is diffuse)
    has_od = (od_conf > conf_thr) & (od_area > 2e-4) & (od_area < 0.06)
    has_fv = (fv_conf > conf_thr) & (fv_area > 5e-5) & (fv_area < 0.03)
    dd = 2 * torch.sqrt(od_area / math.pi).clamp(0.02, 0.3)                       # OD diameter (fraction of width)
    dirx = torch.where(od_c[:, 0] < 0.5, 1.0, -1.0)
    fv_from_od = torch.stack([od_c[:, 0] + dirx * dd_ratio * dd, od_c[:, 1]], 1).clamp(0.1, 0.9)
    # anatomical sanity check: the fovea lies ~2.5 (accept 1.5-4) disc diameters from the OD centre
    dist_dd = (fv_c - od_c).norm(dim=1) / dd
    has_fv = has_fv & (~has_od | ((dist_dd > 1.5) & (dist_dd < 4.0)))
    fovea = torch.where(has_fv[:, None], fv_c, torch.where(has_od[:, None], fv_from_od, centre))
    d = od_c - fovea
    n = d.norm(dim=1, keepdim=True)
    ok = has_od & (n[:, 0] > 0.02)
    u = torch.where(ok[:, None], d / n.clamp_min(1e-6), horiz)
    m = torch.where(has_fv & has_od, 2.0, torch.where(has_od | has_fv, 1.0, 0.0))
    return {"fovea": fovea, "u": u, "v": _superior(u), "mode": m}


def _superior(u):
    v = torch.stack([u[:, 1], -u[:, 0]], 1)               # perpendicular to the OD-fovea axis
    flip = (v[:, 1] > 0) | ((v[:, 1] == 0) & (v[:, 0] < 0))  # image y grows downwards: "up" has negative y
    return torch.where(flip[:, None], -v, v)


def quadrant_index(points: torch.Tensor, frame: dict) -> torch.Tensor:
    """points (B,N,2) normalised (x, y) -> quadrant id (B,N) in 0..3 (SN, ST, IN, IT)."""
    d = points - frame["fovea"][:, None]
    nasal = (d * frame["u"][:, None]).sum(-1) >= 0
    sup = (d * frame["v"][:, None]).sum(-1) >= 0
    return (~sup).long() * 2 + (~nasal).long()


def quadrant_masks(frame: dict, h: int, w: int) -> torch.Tensor:
    """(B,4,h,w) one-hot quadrant masks on an h x w grid."""
    ys, xs = _grid(h, w, frame["fovea"].device)
    pts = torch.stack([xs, ys], -1).view(1, h * w, 2).expand(frame["fovea"].shape[0], -1, -1)
    idx = quadrant_index(pts, frame)
    return F.one_hot(idx, 4).permute(0, 2, 1).reshape(-1, 4, h, w).float()


def quadrant_counts(centroids: torch.Tensor, valid: torch.Tensor, frame: dict) -> torch.Tensor:
    """Lesion counts per quadrant. centroids (B,N,2) normalised, valid (B,N) bool -> (B,4) float."""
    idx = quadrant_index(centroids, frame)
    oh = F.one_hot(idx, 4).float() * valid[..., None].float()
    return oh.sum(1)
