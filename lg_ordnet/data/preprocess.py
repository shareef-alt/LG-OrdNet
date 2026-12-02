"""Crop the black border, square-pad, resize, apply CLAHE, and cache images + masks as PNG.

    python -m lg_ordnet.data.preprocess --csv csv/ddr.csv csv/idrid.csv ... --out cache --size 1024 --workers 8

Writes cache/<dataset>/images/<id>.png, cache/<dataset>/masks/<id>_<CLS>.png and cache/<name>.cached.csv
for each input CSV. Masks get the same crop/pad/resize as the image (nearest-neighbour), stored as 0/255.
"""
from __future__ import annotations

import argparse
import hashlib
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .common import CLASSES, EMPTY, ensure_columns, ensure_dir


def fov_mask(img: np.ndarray, thr: int = 12):
    """Field-of-view mask = largest region that differs from the background colour, estimated from the four
    corners (black for most cameras; some DeepDRiD images have a white background with a date stamp).
    Returns (mask uint8 0/1, background_is_bright)."""
    im = img if img.ndim == 3 else img[..., None]
    h, w = im.shape[:2]
    k = max(4, min(h, w) // 40)
    corners = np.concatenate([im[:k, :k], im[:k, -k:], im[-k:, :k], im[-k:, -k:]]).reshape(-1, im.shape[2])
    bg = np.median(corners, axis=0).astype(np.float32)
    bright = bool(bg.mean() > 128)
    diff = np.abs(cv2.GaussianBlur(im, (5, 5), 0).astype(np.float32) - bg).reshape(h, w, -1).max(axis=2)
    mask = (diff > (30 if bright else thr)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n > 1:                                   # keep the retina, drop text stamps and specks
        mask = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
        if bright:                              # fill holes (dark areas inside the retina); the background may be
            ff = mask.copy()                    # split into several pieces, so flood from every corner
            for cx, cy in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
                if ff[cy, cx] == 0:
                    cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (cx, cy), 1)
            mask = mask | (1 - ff)
    return mask, bright


def fov_bbox(img: np.ndarray, thr: int = 12) -> tuple[int, int, int, int]:
    """Bounding box of the field of view (see fov_mask)."""
    mask, _ = fov_mask(img, thr)
    ys, xs = np.where(mask)
    if len(xs) < 100:
        h, w = img.shape[:2]
        return 0, 0, w, h
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def crop_pad_resize(arr: np.ndarray, bbox, size: int, interp) -> np.ndarray:
    x0, y0, x1, y1 = bbox
    arr = arr[y0:y1, x0:x1]
    h, w = arr.shape[:2]
    s = max(h, w)
    pad = [((s - h) // 2, s - h - (s - h) // 2), ((s - w) // 2, s - w - (s - w) // 2)]
    if arr.ndim == 3:
        pad.append((0, 0))
    arr = np.pad(arr, pad, mode="constant")
    return cv2.resize(arr, (size, size), interpolation=interp)


def clahe_rgb(img_bgr: np.ndarray, clip: float = 2.0, grid: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def read_mask(path: str) -> np.ndarray | None:
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        return None
    if m.ndim == 3:
        m = m.max(axis=2)
    return (m > 0).astype(np.uint8) * 255


def _uid(row) -> str:
    h = hashlib.md5(str(row["image"]).encode()).hexdigest()[:8]
    return f"{Path(row['image']).stem}_{h}"


def process_row(row: dict, out: Path, size: int, use_clahe: bool) -> dict | None:
    img = cv2.imread(row["image"], cv2.IMREAD_COLOR)
    if img is None:
        print(f"WARN unreadable image {row['image']}")
        return None
    orig_hw = img.shape[:2]
    mask, bright = fov_mask(img)
    if bright:                      # white-background photos: make the outside black like every other camera
        img = img * mask[..., None]
    bbox = fov_bbox(img)
    img = crop_pad_resize(img, bbox, size, cv2.INTER_AREA)
    if use_clahe:
        img = clahe_rgb(img)
    uid = _uid(row)
    ddir = ensure_dir(out / row["dataset"] / "images")
    mdir = ensure_dir(out / row["dataset"] / "masks")
    new = dict(row)
    new["image"] = str(ddir / f"{uid}.png")
    cv2.imwrite(new["image"], img)
    # fovea centre -> small disc mask (radius ~ 3% of the image), using the same crop/pad/resize as the image
    fx, fy = str(row.get("fovea_x", "") or ""), str(row.get("fovea_y", "") or "")
    if fx not in ("", "nan") and fy not in ("", "nan"):
        x0, y0, x1, y1 = bbox
        side = max(x1 - x0, y1 - y0)
        px = (float(fx) - x0 + (side - (x1 - x0)) // 2) * size / side
        py = (float(fy) - y0 + (side - (y1 - y0)) // 2) * size / side
        fv = np.zeros((size, size), np.uint8)
        cv2.circle(fv, (int(round(px)), int(round(py))), max(3, int(0.03 * size)), 255, -1)
        mp = mdir / f"{uid}_FV.png"
        cv2.imwrite(str(mp), fv)
        new["mask_FV"] = str(mp)
    for c in CLASSES:
        if c == "FV" and new.get("mask_FV", "") not in ("", "nan", EMPTY) and str(new["mask_FV"]).startswith(str(mdir)):
            continue
        v = str(row.get(f"mask_{c}", "") or "")
        if v in ("", "nan", EMPTY):
            new[f"mask_{c}"] = "" if v == "nan" else v
            continue
        m = read_mask(v)
        if m is None:
            print(f"WARN unreadable mask {v}; class {c} marked not annotated")
            new[f"mask_{c}"] = ""
            continue
        if m.shape[:2] != orig_hw:  # a few datasets store masks at a different resolution
            m = cv2.resize(m, (orig_hw[1], orig_hw[0]), interpolation=cv2.INTER_NEAREST)
        m = crop_pad_resize(m, bbox, size, cv2.INTER_NEAREST)
        if m.max() == 0:
            new[f"mask_{c}"] = EMPTY
            continue
        mp = mdir / f"{uid}_{c}.png"
        cv2.imwrite(str(mp), m)
        new[f"mask_{c}"] = str(mp)
    return new


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-clahe", action="store_true")
    a = ap.parse_args()
    out = ensure_dir(a.out)
    for csv in a.csv:
        df = ensure_columns(pd.read_csv(csv, dtype=str, keep_default_na=False))
        df["grade"] = df["grade"].astype(int)
        fn = partial(process_row, out=out, size=a.size, use_clahe=not a.no_clahe)
        with Pool(a.workers) as pool:
            rows = [r for r in pool.imap(fn, df.to_dict("records"), chunksize=4) if r is not None]
        res = pd.DataFrame(rows, columns=df.columns)
        dst = out / (Path(csv).stem + ".cached.csv")
        res.to_csv(dst, index=False)
        print(f"{csv}: {len(res)}/{len(df)} images cached -> {dst}")


if __name__ == "__main__":
    main()
