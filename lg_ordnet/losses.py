"""Loss functions: partial-label segmentation, boundary, class-balanced CORN, clinical consistency, mean teacher."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

# ------------------------------------------------------------------------------------------------
# segmentation (Dice + focal) with partial labels
# ------------------------------------------------------------------------------------------------


def dice_loss(logits, target, smooth: float = 1.0):
    """per-sample, per-class soft Dice loss -> (B, C)."""
    p = torch.sigmoid(logits.float())
    t = target.float()
    inter = (p * t).sum((-1, -2))
    den = p.sum((-1, -2)) + t.sum((-1, -2))
    return 1 - (2 * inter + smooth) / (den + smooth)


def focal_loss(logits, target, gamma: float = 2.0):
    """per-sample, per-class mean focal BCE -> (B, C)."""
    logits, target = logits.float(), target.float()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pt = torch.exp(-bce)
    return ((1 - pt) ** gamma * bce).mean((-1, -2))


def seg_loss(logits, target, label_mask, class_w):
    """logits/target (B,C,H,W); label_mask (B,C) 1 = annotated; class_w (C,)."""
    l = dice_loss(logits, target) + focal_loss(logits, target)
    w = label_mask * class_w[None]
    return (l * w).sum() / w.sum().clamp_min(1.0)


# ------------------------------------------------------------------------------------------------
# boundary
# ------------------------------------------------------------------------------------------------
_SOBEL = torch.tensor([[1., 0., -1.], [2., 0., -2.], [1., 0., -1.]])


def sobel_edges(mask):
    """mask (B,C,H,W) in {0,1} -> binary edge map (B,C,H,W)."""
    B, C, H, W = mask.shape
    kx = _SOBEL.to(mask.device, mask.dtype).view(1, 1, 3, 3)
    m = mask.reshape(B * C, 1, H, W)
    gx = F.conv2d(m, kx, padding=1)
    gy = F.conv2d(m, kx.transpose(-1, -2), padding=1)
    return ((gx.abs() + gy.abs()) > 0).float().reshape(B, C, H, W)


def boundary_loss(edge_logits, masks, label_mask, max_pos_w: float = 50.0):
    if edge_logits is None:
        return edge_logits
    tgt = sobel_edges(masks.float())
    pos = tgt.sum((-1, -2), keepdim=True)
    neg = tgt.shape[-1] * tgt.shape[-2] - pos
    pw = (neg / pos.clamp_min(1)).clamp(max=max_pos_w)
    l = F.binary_cross_entropy_with_logits(edge_logits.float(), tgt, reduction="none")
    l = (l * (1 + (pw - 1) * tgt)).mean((-1, -2))
    w = label_mask
    return (l * w).sum() / w.sum().clamp_min(1.0)


# ------------------------------------------------------------------------------------------------
# ordinal (CORN) with effective-number class weights
# ------------------------------------------------------------------------------------------------


def effective_number_weights(counts, beta: float = 0.999):
    counts = np.asarray(counts, dtype=np.float64)
    eff = (1 - beta ** np.maximum(counts, 1)) / (1 - beta)
    w = 1.0 / eff
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def corn_loss(logits, y, class_w=None):
    """CORN loss. logits (B, K-1) conditional logits, y (B,) in 0..K-1 (rows with y<0 are ignored)."""
    keep = y >= 0
    logits, y = logits[keep].float(), y[keep]
    if len(y) == 0:
        return logits.sum() * 0
    total, n = 0.0, 0.0
    for k in range(logits.shape[1]):
        sel = y >= k                        # condition on y > k-1
        if sel.sum() == 0:
            continue
        tgt = (y[sel] > k).float()
        l = F.binary_cross_entropy_with_logits(logits[sel, k], tgt, reduction="none")
        if class_w is not None:
            w = class_w.to(l.device)[y[sel]]
            total = total + (l * w).sum()
            n = n + w.sum()
        else:
            total = total + l.sum()
            n = n + sel.sum()
    return total / n


# ------------------------------------------------------------------------------------------------
# clinical consistency: visible lesions imply grade >= 1 (ICDR)
# ------------------------------------------------------------------------------------------------


def lesion_presence(seg_logits, topk: int = 50):
    p = torch.sigmoid(seg_logits[:, :4].float()).flatten(2)
    k = min(topk, p.shape[-1])
    return p.topk(k, dim=-1).values.mean(-1)          # (B,4)


def clinical_loss(seg_logits, ord_logits, topk: int = 50):
    pi = lesion_presence(seg_logits, topk).detach().max(1).values
    p_gt0 = torch.sigmoid(ord_logits[:, 0].float())    # P(y > 0)
    return F.relu(pi - p_gt0).mean()


# ------------------------------------------------------------------------------------------------
# mean teacher
# ------------------------------------------------------------------------------------------------


def mean_teacher_loss(student_out, teacher_out, conf: float = 0.9):
    s_seg, t_seg = student_out["seg"][:, :4].float(), teacher_out["seg"][:, :4].float()
    tp = torch.sigmoid(t_seg)
    confident = ((tp > conf) | (tp < 1 - conf)).float()
    hard = (tp > 0.5).float()
    bce = F.binary_cross_entropy_with_logits(s_seg, hard, reduction="none")
    seg = (bce * confident).sum() / confident.sum().clamp_min(1.0)
    sp = torch.sigmoid(s_seg) * confident
    inter = (sp * hard).sum((-1, -2))
    dice = 1 - (2 * inter + 1) / (sp.sum((-1, -2)) + (hard * confident).sum((-1, -2)) + 1)
    loss = seg + dice.mean()
    if "ord" in student_out and "ord" in teacher_out:
        from .models.ordinal import corn_cum_probs
        loss = loss + F.mse_loss(corn_cum_probs(student_out["ord"]), corn_cum_probs(teacher_out["ord"]))
    return loss


def sigmoid_rampup(step: int, total: int) -> float:
    if total <= 0:
        return 1.0
    t = np.clip(step / total, 0.0, 1.0)
    return float(np.exp(-5.0 * (1.0 - t) ** 2))


# ------------------------------------------------------------------------------------------------
# 4-2-1 rule: per-quadrant haemorrhage counts and the severe-NPDR hinge
# ------------------------------------------------------------------------------------------------
def he_count_targets(out, batch_pts, batch_valid):
    """Ground-truth haemorrhage counts per anatomical quadrant, using the model's own (detached) frame."""
    from .models.anatomy import quadrant_counts
    frame = {"fovea": out["fovea"], "u": out["axis_u"], "v": out["axis_v"]}
    return quadrant_counts(batch_pts, batch_valid, frame)          # (B,4)


def count_loss(he_count_log, target_counts, has_he):
    """Smooth-L1 on log(1 + count), only for images whose haemorrhages are annotated."""
    if not has_he.any():
        return he_count_log.sum() * 0
    l = F.smooth_l1_loss(he_count_log.float()[has_he], torch.log1p(target_counts[has_he]), reduction="mean")
    return l


def rule421_loss(he_count_log, ord_logits, he_thr: float = 20.0, tau: float = 2.0,
                 target_counts=None, has_he=None):
    """ICDR severe NPDR (the '4' of the 4-2-1 rule): more than `he_thr` intraretinal haemorrhages in each of the
    four quadrants => grade >= 3.  r = prod_q sigmoid((count_q - he_thr) / tau) is a soft 'rule met' score;
    the loss pushes P(y > 2) up to at least r. Uses ground-truth counts where haemorrhages are annotated,
    otherwise the (detached) predicted counts. One-sided: severe NPDR can also come from venous beading / IRMA."""
    from .models.ordinal import corn_cum_probs
    counts = torch.expm1(he_count_log.detach().float().clamp_min(0))
    if target_counts is not None and has_he is not None:
        counts = torch.where(has_he[:, None], target_counts.float(), counts)
    r = torch.sigmoid((counts - he_thr) / tau).prod(1)
    p_severe = corn_cum_probs(ord_logits)[:, 2]                    # P(y > 2) = P(grade >= 3)
    return F.relu(r - p_severe).mean()
