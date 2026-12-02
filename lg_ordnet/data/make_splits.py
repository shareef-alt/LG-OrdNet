"""Merge cached CSVs into one master table with patient-level train/val/test splits.

    python -m lg_ordnet.data.make_splits --csv cache/*.cached.csv --out data/master.csv \
        --exclude-overlap maples_ids.txt

Rules
-----
* role == "external"  -> split "external" (never trained or tuned on).
* Official splits are kept (DDR, IDRiD, FIVES, DeepDRiD). A row with no official split is assigned by
  patient: train / val / test fractions per dataset (default 0.8 / 0.1 / 0.1; APTOS 0.9 / 0.1 / 0).
* Leakage guard: if one patient ends up in several splits of the same dataset (e.g. a DDR image that is
  in the segmentation train set and the grading test set), all of that patient's rows move to the most
  held-out split (external > test > val > train) and a warning is printed.
* --exclude-overlap: a text file of image stems (one per line) that must not appear in training, e.g.
  the 198 Messidor images used by MAPLES-DR when Messidor-2 is the external test set.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import ensure_columns

DEFAULT_FRAC = (0.8, 0.1, 0.1)
DATASET_FRAC = {"aptos": (0.9, 0.1, 0.0), "eyepacs": (0.85, 0.05, 0.10)}
RANK = {"train": 0, "val": 1, "test": 2, "external": 3}


def assign(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = df.copy()
    df.loc[df["role"] == "external", "split"] = "external"
    for ds, sub in df[df["split"] == ""].groupby("dataset"):
        fr = DATASET_FRAC.get(ds, DEFAULT_FRAC)
        pats = np.array(sub["patient_id"].unique(), dtype=object)
        rng.shuffle(pats)
        n = len(pats)
        n_tr, n_va = int(round(fr[0] * n)), int(round(fr[1] * n))
        lab = {p: "train" for p in pats[:n_tr]}
        lab.update({p: "val" for p in pats[n_tr:n_tr + n_va]})
        lab.update({p: "test" for p in pats[n_tr + n_va:]})
        df.loc[sub.index, "split"] = sub["patient_id"].map(lab)
    # leakage guard
    for (ds, pid), sub in df.groupby(["dataset", "patient_id"]):
        if sub["split"].nunique() > 1:
            worst = max(sub["split"], key=lambda s: RANK[s])
            print(f"WARN leakage guard: {ds}/{pid} in {sorted(sub['split'].unique())} -> {worst}")
            df.loc[sub.index, "split"] = worst
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--exclude-overlap", help="file of image stems to drop from train/val")
    a = ap.parse_args()
    df = pd.concat([ensure_columns(pd.read_csv(c, dtype=str, keep_default_na=False)) for c in a.csv], ignore_index=True)
    df["grade"] = df["grade"].astype(int)
    df["split"] = df["split"].replace({"valid": "val", "validation": "val"})
    df = assign(df, a.seed)
    if a.exclude_overlap:
        stems = {s.strip() for s in Path(a.exclude_overlap).read_text().split() if s.strip()}
        orig_stem = df["image"].map(lambda p: Path(p).stem.rsplit("_", 1)[0])
        drop = orig_stem.isin(stems) & df["split"].isin(["train", "val"])
        print(f"excluding {drop.sum()} overlapping images from train/val")
        df = df[~drop]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.groupby(["dataset", "split"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
