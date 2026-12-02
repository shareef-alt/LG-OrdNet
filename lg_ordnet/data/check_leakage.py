"""Find duplicate photographs between training and evaluation splits.

    python -m lg_ordnet.data.check_leakage --csv data/master.csv --out results/leakage_pairs.csv \
        --write-clean data/master_clean.csv

Filename/patient-based splits cannot catch the same photograph stored under two names (e.g. IDRiD segmentation
images that are also IDRiD grading-test images, or duplicates across public datasets). Two stages:
  1. candidates: 256-bit difference hash (16x16) of every image; pairs within --max-dist bits
  2. confirmation: Pearson correlation of 128x128 grey thumbnails >= --min-corr
Only confirmed pairs are reported. Defaults were calibrated on the real DeepDRiD release (2,000 images):
200/200 re-encoded duplicates (JPEG q70, +5% brightness, 1-px shift, rescale) fell within 14 bits and r >= 0.991,
while the closest pair of different photographs reached 24 bits / r = 0.986. The check found one genuine duplicate
in DeepDRiD (420_l2 = 410_l1, filed under two patient IDs). Inspect `corr` and the images when in doubt.
Exit code 1 if any confirmed pair is found.
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

from .common import ensure_columns

HS = 16          # hash grid -> HS*HS bits
TH = 128         # thumbnail for correlation


def features(path: str):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    small = cv2.resize(img, (HS + 1, HS), interpolation=cv2.INTER_AREA)
    bits = np.packbits((small[:, 1:] > small[:, :-1]).flatten())
    thumb = cv2.resize(img, (TH, TH), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    thumb = (thumb - thumb.mean()) / (thumb.std() + 1e-6)
    return bits, thumb.astype(np.float16)


_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)


def pairs_between(bits, thumbs, a_idx, b_idx, max_dist, min_corr):
    """Confirmed duplicate pairs (i in a_idx, j in b_idx, hash bits, corr)."""
    ab, at = bits[a_idx], thumbs[a_idx].astype(np.float32)
    out, n_cand = [], 0
    for j in b_idx:
        d = _POP[np.bitwise_xor(ab, bits[j])].sum(1)
        cand = np.flatnonzero(d <= max_dist)
        n_cand += len(cand)
        if not len(cand):
            continue
        r = at[cand] @ thumbs[j].astype(np.float32) / (TH * TH)
        out += [(a_idx[k], j, int(d[k]), float(rv)) for k, rv in zip(cand, r) if rv >= min_corr]
    return out, n_cand


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--max-dist", type=int, default=18, help="candidate threshold in bits (of 256)")
    ap.add_argument("--min-corr", type=float, default=0.99, help="confirmation threshold (Pearson r of thumbnails)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="leakage_pairs.csv")
    ap.add_argument("--write-clean", help="write a copy of the csv without the duplicated test/external images "
                                          "(no retraining needed: re-run evaluate.py on this csv)")
    a = ap.parse_args()
    df = ensure_columns(pd.read_csv(a.csv, dtype=str, keep_default_na=False)).reset_index(drop=True)
    with Pool(a.workers) as pool:
        feats = pool.map(features, df["image"].tolist(), chunksize=64)
    ok = np.array([f is not None for f in feats])
    if (~ok).sum():
        print(f"WARN {(~ok).sum()} images could not be read")
    nb = HS * HS // 8
    bits = np.stack([f[0] if f is not None else np.zeros(nb, np.uint8) for f in feats])
    thumbs = np.stack([f[1] if f is not None else np.zeros(TH * TH, np.float16) for f in feats])
    train_idx = np.flatnonzero(df["split"].isin(["train", "val"]).values & ok)
    eval_idx = np.flatnonzero(df["split"].isin(["test", "external"]).values & ok)
    found, n_cand = pairs_between(bits, thumbs, train_idx, eval_idx, a.max_dist, a.min_corr)
    rows = [{"eval_image": df.at[j, "image"], "eval_dataset": df.at[j, "dataset"], "eval_split": df.at[j, "split"],
             "train_image": df.at[i, "image"], "train_dataset": df.at[i, "dataset"], "train_split": df.at[i, "split"],
             "hash_bits": d, "corr": round(r, 4)} for i, j, d, r in found]
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(f"compared {len(eval_idx)} test/external images with {len(train_idx)} train/val images "
          f"({n_cand} hash candidates checked)")
    if len(out) and a.write_clean:
        clean = df[~df["image"].isin(set(out["eval_image"]))]
        clean.to_csv(a.write_clean, index=False)
        print(f"wrote {a.write_clean}: removed {len(df) - len(clean)} evaluation images that duplicate training data")
    if len(out):
        print(f"FOUND {len(out)} duplicate pairs ({out['eval_image'].nunique()} distinct evaluation images) -> {a.out}")
        print(out.groupby(["eval_dataset", "eval_split", "train_dataset"]).size().rename("pairs").to_string())
        raise SystemExit(1)
    print("no duplicates found")


if __name__ == "__main__":
    main()
