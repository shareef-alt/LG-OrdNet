"""Mixed-source dataset with partial lesion labels, and the batch sampler."""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

from .common import CLASSES, EMPTY, LESIONS, ensure_columns
from .transforms import (cutout, geometric, lesion_biased_crop, photometric, to_tensor_img, to_tensor_masks)

LESION_IDX = [CLASSES.index(c) for c in LESIONS]
HE_IDX = CLASSES.index("HE")
MAX_LESIONS = 256          # haemorrhage centroids kept per image (for the per-quadrant count targets)


def lesion_centroids(mask: np.ndarray, max_n: int = MAX_LESIONS):
    """Connected-component centroids of a binary mask -> (max_n,2) normalised (x, y) and a validity vector."""
    pts = np.zeros((max_n, 2), np.float32)
    valid = np.zeros(max_n, bool)
    if mask.any():
        n, _, _, cents = cv2.connectedComponentsWithStats((mask > 127).astype(np.uint8), connectivity=8)
        c = cents[1:][:max_n]                    # drop background
        pts[:len(c)] = c / np.array([mask.shape[1], mask.shape[0]], np.float32)
        valid[:len(c)] = True
    return pts, valid


def load_table(csv: str) -> pd.DataFrame:
    df = ensure_columns(pd.read_csv(csv, dtype=str, keep_default_na=False))
    df["grade"] = df["grade"].astype(int)
    for c in CLASSES:
        df[f"mask_{c}"] = df[f"mask_{c}"].fillna("")
    df["has_mask"] = df[[f"mask_{c}" for c in LESIONS]].ne("").any(axis=1)
    df["has_grade"] = df["grade"] >= 0
    return df


class FundusDataset(Dataset):
    """
    mode = "sup"   : image, masks [6,H,W], label_mask [6], grade (or -1)
    mode = "unlab" : weak view, strong view (same geometry), for mean-teacher consistency
    mode = "eval"  : image, masks, label_mask, grade, index (no augmentation)
    """

    def __init__(self, df: pd.DataFrame, size: int, mode: str = "sup", train: bool = True,
                 crop: int | None = None, p_lesion_crop: float = 0.5):
        self.df = df.reset_index(drop=True)
        self.size, self.mode, self.train = size, mode, train
        self.crop, self.p_lesion_crop = crop, p_lesion_crop

    def __len__(self):
        return len(self.df)

    def _load(self, r):
        img = cv2.imread(r["image"], cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(r["image"])
        if img.shape[0] != self.size or img.shape[1] != self.size:
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        masks = np.zeros((self.size, self.size, len(CLASSES)), np.uint8)
        label_mask = np.zeros(len(CLASSES), np.float32)
        for i, c in enumerate(CLASSES):
            v = r[f"mask_{c}"]
            if v == "":
                continue
            label_mask[i] = 1.0
            if v == EMPTY:
                continue
            m = cv2.imread(v, cv2.IMREAD_GRAYSCALE)
            if m is None:
                label_mask[i] = 0.0
                continue
            if m.shape[0] != self.size:
                m = cv2.resize(m, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
            masks[..., i] = (m > 127).astype(np.uint8) * 255
        return img, masks, label_mask

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img, masks, label_mask = self._load(r)
        grade = int(r["grade"])
        if self.mode == "unlab":
            img, masks = geometric(img, masks)
            weak = photometric(img, 0.3)
            strong = cutout(photometric(img, 1.0))
            return {"weak": to_tensor_img(weak), "strong": to_tensor_img(strong), "index": i}
        if self.train and self.mode == "sup":
            if self.crop:
                img, masks = lesion_biased_crop(img, masks, self.crop,
                                                [j for j in LESION_IDX if label_mask[j] > 0], self.p_lesion_crop)
            img, masks = geometric(img, masks)
            img = photometric(img, 0.5)
        he_pts, he_valid = lesion_centroids(masks[..., HE_IDX]) if label_mask[HE_IDX] > 0 else \
            (np.zeros((MAX_LESIONS, 2), np.float32), np.zeros(MAX_LESIONS, bool))
        return {"image": to_tensor_img(img), "masks": to_tensor_masks(masks),
                "label_mask": torch.from_numpy(label_mask), "grade": torch.tensor(grade), "index": i,
                "he_pts": torch.from_numpy(he_pts), "he_valid": torch.from_numpy(he_valid)}


def sample_weights(df: pd.DataFrame, masked_ratio: float | None = 0.25, grade_power: float = 0.5) -> np.ndarray:
    """Per-row sampling weights.

    * graded rows: weight ~ 1 / count(grade) ** grade_power  (0.5 = square-root balancing)
    * if masked_ratio is set, rows with lesion masks get a total share of masked_ratio of the draws
    """
    w = np.ones(len(df), dtype=np.float64)
    g = df["grade"].values
    has_g = g >= 0
    if has_g.any():
        counts = pd.Series(g[has_g]).value_counts()
        w[has_g] = [1.0 / counts[x] ** grade_power for x in g[has_g]]
        w[has_g] /= w[has_g].mean()
    m = df["has_mask"].values
    if masked_ratio is not None and m.any() and (~m).any():
        w[m] *= masked_ratio / w[m].sum()
        w[~m] *= (1 - masked_ratio) / w[~m].sum()
    return w / w.sum()


class DistributedWeightedSampler(Sampler):
    """Weighted sampling with replacement that also works under DDP.

    `num_samples` is drawn by EVERY rank, so the number of optimizer steps per epoch does not depend on the GPU
    count (3 GPUs see 3x the images per epoch at the same step count). Dividing by the world size instead gave
    3x fewer steps on 3 GPUs and under-trained the rare lesion classes (found on the KLEF cluster, Nov 2026)."""

    def __init__(self, weights, num_samples: int, rank: int = 0, world_size: int = 1, seed: int = 0):
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.num_samples = int(num_samples)
        self.rank, self.world, self.seed, self.epoch = rank, world_size, seed, 0

    def set_epoch(self, e):
        self.epoch = e

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + 1000 * self.epoch + self.rank)
        return iter(torch.multinomial(self.weights, self.num_samples, replacement=True, generator=g).tolist())

    def __len__(self):
        return self.num_samples
