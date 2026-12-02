"""Evaluation metrics: QWK, ECE, referable-DR AUC, per-grade sensitivity, referral curves, Dice/IoU/AUPR,
bootstrap confidence intervals and the DeLong test for paired AUCs."""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import (accuracy_score, average_precision_score, cohen_kappa_score, confusion_matrix, f1_score,
                             roc_auc_score)


def qwk(y, p):
    return float(cohen_kappa_score(y, p, weights="quadratic", labels=list(range(5))))


def ece(probs, y, n_bins: int = 15):
    """Expected calibration error of the top-class probability (probs: N x K)."""
    conf = probs.max(1)
    pred = probs.argmax(1)
    acc = (pred == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def grading_metrics(y, pred, cum, class_probs):
    """y, pred: (N,) ints; cum: (N,4) P(y>k); class_probs: (N,5)."""
    y, pred = np.asarray(y), np.asarray(pred)
    ref_true = (y >= 2).astype(int)
    ref_score = cum[:, 1]                       # P(y > 1) = P(referable)
    ref_pred = (pred >= 2).astype(int)
    cm = confusion_matrix(y, pred, labels=list(range(5)))
    per_grade_sens = {f"sens_grade{k}": float(cm[k, k] / cm[k].sum()) if cm[k].sum() else float("nan") for k in range(5)}
    tn, fp, fn, tp = confusion_matrix(ref_true, ref_pred, labels=[0, 1]).ravel()
    out = {
        "n": int(len(y)), "qwk": qwk(y, pred), "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=list(range(5)), zero_division=0)),
        "ece": ece(class_probs, y),
        "referable_auc": float(roc_auc_score(ref_true, ref_score)) if 0 < ref_true.sum() < len(ref_true) else float("nan"),
        "referable_sens": float(tp / (tp + fn)) if tp + fn else float("nan"),
        "referable_spec": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "confusion_matrix": cm.tolist(),
    }
    out.update(per_grade_sens)
    return out


def referral_curve(y, pred, uncertainty, rates=(0.0, 0.05, 0.10, 0.20, 0.30)):
    """Metrics on the images kept after referring the most uncertain fraction."""
    y, pred, u = map(np.asarray, (y, pred, uncertainty))
    order = np.argsort(u)          # most certain first
    rows = []
    for r in rates:
        keep = order[: int(round(len(y) * (1 - r)))]
        if len(keep) < 2:
            continue
        yk, pk = y[keep], pred[keep]
        rt, rp = (yk >= 2).astype(int), (pk >= 2).astype(int)
        sens = ((rt == 1) & (rp == 1)).sum() / max(rt.sum(), 1)
        rows.append({"referral_rate": r, "n_kept": int(len(keep)), "qwk": qwk(yk, pk),
                     "accuracy": float((yk == pk).mean()), "referable_sens": float(sens)})
    return rows


def bootstrap_ci(fn, *arrays, n: int = 1000, seed: int = 0, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    N = len(arrays[0])
    vals = []
    for _ in range(n):
        idx = rng.integers(0, N, N)
        try:
            vals.append(fn(*[np.asarray(a)[idx] for a in arrays]))
        except ValueError:
            continue
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


class SegAccumulator:
    """Accumulates per-class Dice/IoU over images and pixel scores for AUPR (subsampled to bound memory)."""

    GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)   # candidate binarisation thresholds

    def __init__(self, classes, max_pixels_per_image: int = 20000, seed: int = 0, thresholds=None):
        self.classes = classes
        # per-class binarisation threshold (default 0.5); tuned values come from a validation split
        self.thr = np.full(len(classes), 0.5) if thresholds is None else np.asarray(thresholds, dtype=float)
        self.g_inter = np.zeros((len(classes), len(self.GRID)))
        self.g_psum = np.zeros((len(classes), len(self.GRID)))
        self.inter = np.zeros(len(classes))
        self.psum = np.zeros(len(classes))
        self.tsum = np.zeros(len(classes))
        self.union = np.zeros(len(classes))
        self.scores = [[] for _ in classes]
        self.labels = [[] for _ in classes]
        self.k = max_pixels_per_image
        self.rng = np.random.default_rng(seed)

    def update(self, prob, target, label_mask):
        """prob/target: (C,H,W) numpy; label_mask (C,)."""
        for c in range(len(self.classes)):
            if label_mask[c] < 0.5:
                continue
            p, t = prob[c], target[c] > 0.5
            pb = p > self.thr[c]
            pt = p[t]
            self.g_inter[c] += (pt[None, :] > self.GRID[:, None]).sum(1)
            self.g_psum[c] += (p.ravel()[None, :] > self.GRID[:, None]).sum(1) if p.size <= 2_000_000 else \
                np.array([(p > g).sum() for g in self.GRID])
            self.inter[c] += (pb & t).sum()
            self.psum[c] += pb.sum()
            self.tsum[c] += t.sum()
            self.union[c] += (pb | t).sum()
            # stratified subsample: all positive pixels (capped) + random negatives
            pos = np.flatnonzero(t)
            neg = np.flatnonzero(~t)
            if len(pos) > self.k // 2:
                pos = self.rng.choice(pos, self.k // 2, replace=False)
            neg = self.rng.choice(neg, min(len(neg), self.k - len(pos)), replace=False) if len(neg) else neg
            sel = np.concatenate([pos, neg])
            self.scores[c].append(p.ravel()[sel])
            self.labels[c].append(t.ravel()[sel])

    def best_thresholds(self):
        """Per-class threshold maximising pooled Dice over GRID (0.5 for classes never seen)."""
        thr = np.full(len(self.classes), 0.5)
        for c in range(len(self.classes)):
            if self.tsum[c] > 0:
                d = 2 * self.g_inter[c] / np.maximum(self.g_psum[c] + self.tsum[c], 1)
                thr[c] = float(self.GRID[int(np.argmax(d))])
        return thr

    def result(self):
        out = {}
        for c, name in enumerate(self.classes):
            if self.tsum[c] == 0 and self.psum[c] == 0:
                continue
            out[f"dice_{name}"] = float(2 * self.inter[c] / max(self.psum[c] + self.tsum[c], 1))
            out[f"iou_{name}"] = float(self.inter[c] / max(self.union[c], 1))
            if self.scores[c]:
                s, l = np.concatenate(self.scores[c]), np.concatenate(self.labels[c])
                if 0 < l.sum() < len(l):
                    out[f"aupr_{name}"] = float(average_precision_score(l, s))
        lesion = [v for k, v in out.items() if k.startswith("dice_") and k[5:] in ("MA", "HE", "EX", "SE")]
        if lesion:
            out["mean_lesion_dice"] = float(np.mean(lesion))
        # Dice at the fixed 0.5 threshold, reported alongside when tuned thresholds are in use
        if not np.allclose(self.thr, 0.5):
            i5 = int(np.argmin(np.abs(self.GRID - 0.5)))
            d5 = {}
            for c, name in enumerate(self.classes):
                if self.tsum[c] > 0 or self.g_psum[c, i5] > 0:
                    d5[name] = float(2 * self.g_inter[c, i5] / max(self.g_psum[c, i5] + self.tsum[c], 1))
            out["dice_at_0.5"] = d5
            les5 = [v for k, v in d5.items() if k in ("MA", "HE", "EX", "SE")]
            if les5:
                out["mean_lesion_dice_at_0.5"] = float(np.mean(les5))
            out["thresholds"] = dict(zip(self.classes, self.thr.round(2).tolist()))
        return out


# --------------------------- DeLong test for two correlated AUCs ---------------------------------
def _midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(N)
    out[J] = T
    return out


def delong_test(y_true, score_a, score_b):
    """Two-sided p-value for H0: AUC(a) == AUC(b) on the same cases (DeLong et al. 1988)."""
    y_true = np.asarray(y_true).astype(int)
    order = np.argsort(-y_true, kind="mergesort")
    preds = np.vstack([np.asarray(score_a)[order], np.asarray(score_b)[order]])
    m = int(y_true.sum())
    n = len(y_true) - m
    tx, ty, tz = (np.empty((2, m)), np.empty((2, n)), np.empty((2, m + n)))
    for r in range(2):
        tx[r], ty[r], tz[r] = _midrank(preds[r, :m]), _midrank(preds[r, m:]), _midrank(preds[r])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    lvar = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(max(lvar, 1e-12))
    return float(aucs[0]), float(aucs[1]), float(2 * stats.norm.sf(abs(z)))
