"""Paired bootstrap comparison of two models' predictions on the same test images.

    python scripts/paired_bootstrap.py --ref results/stage2_detach/messidor2/predictions.csv \
        --other results/abl_c2_no_rule421/messidor2/predictions.csv --n 2000

Reports the difference (other - reference) in quadratic weighted kappa and in AUC for referable DR
(grade >= 2, scored by P(grade > 1)), with a percentile 95% CI and a two-sided bootstrap p-value.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score


def metrics(y, pred, p_ref):
    qwk = cohen_kappa_score(y, pred, weights="quadratic")
    r = (y >= 2).astype(int)
    auc = roc_auc_score(r, p_ref) if 0 < r.sum() < len(r) else np.nan
    return np.array([qwk, auc])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--other", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    A = pd.read_csv(a.ref)[["image", "grade", "pred", "p_gt1"]]
    B = pd.read_csv(a.other)[["image", "pred", "p_gt1"]]
    m = A.merge(B, on="image", suffixes=("_a", "_b"))
    y = m["grade"].to_numpy().astype(int)
    pa, pb = m["pred_a"].to_numpy().astype(int), m["pred_b"].to_numpy().astype(int)
    ra, rb = m["p_gt1_a"].to_numpy(), m["p_gt1_b"].to_numpy()
    obs = metrics(y, pb, rb) - metrics(y, pa, ra)
    rng = np.random.default_rng(a.seed)
    d = np.empty((a.n, 2))
    for i in range(a.n):
        j = rng.integers(0, len(y), len(y))
        d[i] = metrics(y[j], pb[j], rb[j]) - metrics(y[j], pa[j], ra[j])
    print(f"n = {len(y)} paired images, {a.n} bootstrap resamples")
    for k, name in enumerate(["QWK", "AUC (referable)"]):
        lo, hi = np.nanpercentile(d[:, k], [2.5, 97.5])
        p = min(1.0, 2 * min((d[:, k] <= 0).mean(), (d[:, k] >= 0).mean()))
        print(f"{name:16s} delta = {obs[k]:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  p = {p:.3f}")


if __name__ == "__main__":
    main()
