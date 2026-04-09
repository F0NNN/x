"""Evaluation metrics for retrieval and ranking."""

from __future__ import annotations

import torch
import numpy as np


def recall_at_k(
    scores: np.ndarray, labels: np.ndarray, k: int = 100
) -> float:
    """Recall@K for retrieval evaluation.

    Args:
        scores: (N, M) similarity scores (N queries, M candidates)
        labels: (N, M) binary relevance labels
        k: cutoff

    Returns:
        Mean Recall@K
    """
    recalls = []
    for i in range(scores.shape[0]):
        top_k_idx = np.argsort(scores[i])[::-1][:k]
        relevant = labels[i].sum()
        if relevant == 0:
            continue
        hits = labels[i][top_k_idx].sum()
        recalls.append(hits / min(relevant, k))
    return float(np.mean(recalls)) if recalls else 0.0


def ndcg_at_k(
    scores: np.ndarray, labels: np.ndarray, k: int = 10
) -> float:
    """NDCG@K for ranking evaluation.

    Args:
        scores: (N,) predicted scores for a single query's candidates
        labels: (N,) relevance labels (can be graded)
        k: cutoff

    Returns:
        NDCG@K score
    """
    order = np.argsort(scores)[::-1][:k]
    dcg = sum(
        labels[order[i]] / np.log2(i + 2)
        for i in range(min(k, len(order)))
    )

    ideal_order = np.argsort(labels)[::-1][:k]
    idcg = sum(
        labels[ideal_order[i]] / np.log2(i + 2)
        for i in range(min(k, len(ideal_order)))
    )

    return float(dcg / idcg) if idcg > 0 else 0.0


def auc_score(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute AUC from logits and binary labels."""
    probs = torch.sigmoid(logits).detach().cpu().numpy()
    targets = labels.detach().cpu().numpy()

    # Simple AUC via sorting
    desc_indices = np.argsort(probs)[::-1]
    sorted_targets = targets[desc_indices]

    n_pos = sorted_targets.sum()
    n_neg = len(sorted_targets) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5

    cum_pos = np.cumsum(sorted_targets)
    cum_neg = np.arange(1, len(sorted_targets) + 1) - cum_pos

    # AUC = sum of recall gains * FPR at each threshold
    tpr = cum_pos / n_pos
    fpr = cum_neg / n_neg

    # Trapezoidal integration
    auc = np.trapz(tpr, fpr)
    return float(abs(auc))


def calibration_error(
    logits: torch.Tensor, labels: torch.Tensor, n_bins: int = 10
) -> float:
    """Expected Calibration Error (ECE)."""
    probs = torch.sigmoid(logits).detach().cpu().numpy()
    targets = labels.detach().cpu().numpy()

    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (probs >= bin_edges[i]) & (probs < bin_edges[i + 1])
        if mask.sum() == 0:
            continue
        bin_conf = probs[mask].mean()
        bin_acc = targets[mask].mean()
        ece += mask.sum() * abs(bin_conf - bin_acc)

    return float(ece / len(probs))
