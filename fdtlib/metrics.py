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


def detection_metrics(p_stego: np.ndarray, labels: np.ndarray, classes: list[str]) -> dict:
    y = (labels > 0).astype(int)
    out = {"n": len(y), "auc": auc(p_stego, y)}
    for fpr in (1e-2, 1e-3):
        if (r := recall_at_fpr(p_stego, y, fpr)) is not None:
            out[f"recall_at_fpr_{fpr:g}"] = r
    # P_E = min over thresholds of (P_FA + P_MD) / 2
    thr = np.unique(p_stego)
    if len(thr) > 2000:
        thr = np.quantile(p_stego, np.linspace(0, 1, 2001))
    pfa = np.array([(p_stego[y == 0] >= t).mean() for t in thr])
    pmd = np.array([(p_stego[y == 1] < t).mean() for t in thr])
    out["p_e"] = float(np.min((pfa + pmd) / 2))
    for i, c in enumerate(classes[1:], 1):
        m = (labels == 0) | (labels == i)
        out[f"auc_{c}"] = auc(p_stego[m], (labels[m] == i).astype(int))
    return out
