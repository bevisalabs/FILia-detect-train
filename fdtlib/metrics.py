"""Detection metrics without scikit-learn (the GPU box does not install it)."""

from __future__ import annotations

import math

import numpy as np


def auc(scores: np.ndarray, y: np.ndarray) -> float:
    pos, neg = scores[y == 1], scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([neg, pos]), kind="mergesort")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    # ties: average ranks
    allv = np.concatenate([neg, pos])
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / cnt)[inv]
    return float((ranks[len(neg) :].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def recall_at_fpr(scores: np.ndarray, y: np.ndarray, fpr: float) -> float | None:
    """Recall on positives at the threshold that keeps false positives <= fpr on negatives.
    None if there are too few negatives to measure that rate."""
    neg = np.sort(scores[y == 0])
    if len(neg) < 1 / fpr:
        return None
    thr = neg[int(math.ceil((1 - fpr) * len(neg))) - 1]
    return float((scores[y == 1] > thr).mean())
