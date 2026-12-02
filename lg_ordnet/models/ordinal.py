"""M6 CORN ordinal head (Shi, Cao & Raschka, Pattern Anal. Appl. 2023) and decoding helpers."""
from __future__ import annotations

import torch
import torch.nn as nn


class CORNHead(nn.Module):
    def __init__(self, d: int, num_classes: int = 5, drop: float = 0.1):
        super().__init__()
        self.fc = nn.Sequential(nn.Dropout(drop), nn.Linear(d, num_classes - 1))

    def forward(self, x):
        return self.fc(x)   # conditional logits: logit P(y > k | y > k-1), k = 0..K-2


def corn_cum_probs(logits: torch.Tensor) -> torch.Tensor:
    """P(y > k) for k = 0..K-2 (monotone non-increasing by construction)."""
    return torch.cumprod(torch.sigmoid(logits.float()), dim=1)


def corn_class_probs(logits: torch.Tensor) -> torch.Tensor:
    """P(y = k) for k = 0..K-1 from the cumulative probabilities."""
    c = corn_cum_probs(logits)
    one = torch.ones_like(c[:, :1])
    zero = torch.zeros_like(c[:, :1])
    upper = torch.cat([one, c], 1)
    lower = torch.cat([c, zero], 1)
    return (upper - lower).clamp_min(0)


def corn_predict(logits_or_cum: torch.Tensor, is_cum: bool = False) -> torch.Tensor:
    c = logits_or_cum if is_cum else corn_cum_probs(logits_or_cum)
    return (c > 0.5).sum(1)
