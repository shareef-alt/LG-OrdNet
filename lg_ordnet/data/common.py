"""Shared constants and the unified CSV schema.

Every dataset importer writes rows with these columns:

    image        absolute path to the fundus image
    dataset      short dataset name (ddr, idrid, fgadr, eophtha, aptos, eyepacs, deepdrid, messidor2, fives, generic)
    patient_id   patient identifier used for patient-level splitting ("" -> image stem is used)
    grade        ICDR grade 0-4, or -1 when the image has no grade
    split        official split if the dataset ships one (train / val / test), else ""
    role         "train" (may be used for training) or "external" (never trained or tuned on)
    fovea_x/_y   optional fovea centre (original pixels); becomes the FV mask (a small disc) during preprocessing
    mask_XX      for XX in CLASSES:
                   path to a binary mask   -> class annotated, mask on disk
                   "EMPTY"                 -> class annotated, no lesion of this type in the image
                   ""                      -> class NOT annotated in this dataset (excluded from the loss)
"""
from __future__ import annotations

import os
from pathlib import Path

LESIONS = ["MA", "HE", "EX", "SE"]          # microaneurysm, haemorrhage, hard exudate, soft exudate
STRUCTURES = ["OD", "VS", "FV"]             # optic disc, vessels, fovea (auxiliary; OD + FV define the quadrants)
CLASSES = LESIONS + STRUCTURES
NUM_GRADES = 5
EMPTY = "EMPTY"

MASK_COLS = [f"mask_{c}" for c in CLASSES]
# fovea_x / fovea_y: optional fovea centre in ORIGINAL image pixels; preprocess.py turns it into the FV mask
COLUMNS = ["image", "dataset", "patient_id", "grade", "split", "role", "fovea_x", "fovea_y"] + MASK_COLS

IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".JPG", ".JPEG", ".PNG", ".TIF")


def make_row(**kw) -> dict:
    row = {c: "" for c in COLUMNS}
    row["grade"] = -1
    row["role"] = "train"
    row.update(kw)
    return row


def ensure_columns(df):
    """Add any missing schema column (older CSVs have no fovea_x / fovea_y / mask_FV)."""
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = -1 if c == "grade" else ("train" if c == "role" else "")
    return df


def list_images(root: str | Path) -> list[Path]:
    root = Path(root)
    return sorted(p for p in root.rglob("*") if p.suffix in IMG_EXT and p.is_file())


def index_by_stem(paths) -> dict[str, Path]:
    return {Path(p).stem: Path(p) for p in paths}


def stem(p) -> str:
    return Path(p).stem


def ensure_dir(p) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def env_or(path: str | None, var: str) -> str | None:
    return path or os.environ.get(var)
