"""Paired image/mask augmentation in numpy + OpenCV (no extra dependency).

Geometric ops are applied identically to the image and all masks. Photometric ops touch the image only.
`weak` = flips + rotation; `strong` = photometric jitter + blur + cutout applied on top of the weak view,
so a teacher (weak) and student (strong) see the same geometry and pseudo-masks stay aligned.
"""
from __future__ import annotations

import random

import cv2
import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def geometric(img: np.ndarray, masks: np.ndarray, max_rot: float = 180.0, scale=(0.9, 1.1)):
    """img HxWx3 uint8, masks HxWxC uint8."""
    if random.random() < 0.5:
        img, masks = img[:, ::-1], masks[:, ::-1]
    if random.random() < 0.5:
        img, masks = img[::-1], masks[::-1]
    h, w = img.shape[:2]
    ang = random.uniform(-max_rot, max_rot)
    sc = random.uniform(*scale)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    img = cv2.warpAffine(np.ascontiguousarray(img), M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    if masks.shape[2]:
        m = np.ascontiguousarray(masks)
        out = np.stack([cv2.warpAffine(m[..., i], M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
                        for i in range(m.shape[2])], axis=2)
        masks = out
    return np.ascontiguousarray(img), np.ascontiguousarray(masks)


def photometric(img: np.ndarray, strength: float = 1.0) -> np.ndarray:
    x = img.astype(np.float32) / 255.0
    # brightness / contrast / saturation
    b = 1 + random.uniform(-0.2, 0.2) * strength
    c = 1 + random.uniform(-0.2, 0.2) * strength
    s = 1 + random.uniform(-0.2, 0.2) * strength
    mean = x.mean(axis=(0, 1), keepdims=True)
    x = (x - mean) * c + mean
    x = x * b
    gray = x.mean(axis=2, keepdims=True)
    x = gray + (x - gray) * s
    # gamma
    g = np.exp(random.uniform(-0.25, 0.25) * strength)
    x = np.clip(x, 0, 1) ** g
    x = (x * 255).astype(np.uint8)
    if random.random() < 0.3 * strength:
        k = random.choice([3, 5])
        x = cv2.GaussianBlur(x, (k, k), 0)
    return x


def cutout(img: np.ndarray, n: int = 2, frac: float = 0.12) -> np.ndarray:
    img = img.copy()
    h, w = img.shape[:2]
    for _ in range(n):
        ch, cw = int(h * frac), int(w * frac)
        y, x = random.randint(0, h - ch), random.randint(0, w - cw)
        img[y:y + ch, x:x + cw] = 0
    return img


def lesion_biased_crop(img, masks, crop: int, lesion_channels, p_lesion: float = 0.5):
    h, w = img.shape[:2]
    if crop >= min(h, w):
        return img, masks
    cy = cx = None
    if lesion_channels and random.random() < p_lesion:
        union = masks[..., lesion_channels].max(axis=2) if masks.shape[2] else None
        if union is not None:
            ys, xs = np.nonzero(union)
            if len(ys):
                i = random.randrange(len(ys))
                cy, cx = ys[i], xs[i]
    if cy is None:
        cy, cx = random.randint(crop // 2, h - crop // 2), random.randint(crop // 2, w - crop // 2)
    y0 = int(np.clip(cy - crop // 2 + random.randint(-crop // 4, crop // 4), 0, h - crop))
    x0 = int(np.clip(cx - crop // 2 + random.randint(-crop // 4, crop // 4), 0, w - crop))
    return img[y0:y0 + crop, x0:x0 + crop], masks[y0:y0 + crop, x0:x0 + crop]


def to_tensor_img(img: np.ndarray):
    import torch
    x = (img[..., ::-1].astype(np.float32) / 255.0 - MEAN) / STD   # BGR -> RGB
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def to_tensor_masks(masks: np.ndarray):
    import torch
    return torch.from_numpy(np.ascontiguousarray(masks.transpose(2, 0, 1)).astype(np.float32) / 255.0)
