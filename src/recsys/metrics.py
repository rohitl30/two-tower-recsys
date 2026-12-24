"""Ranking, diversity, coverage, and cold-start evaluation metrics."""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

import numpy as np


def recall_at_k(recommended: Sequence[int], ground_truth: set[int], k: int) -> float:
    """Fraction of relevant ground-truth items retrieved in the top-K list."""
    if not ground_truth:
        return 0.0
    hits = sum(1 for item in recommended[:k] if item in ground_truth)
    return hits / len(ground_truth)


def hit_rate_at_k(recommended: Sequence[int], ground_truth: set[int], k: int) -> float:
    """1.0 if at least one relevant item appears in top-K, else 0.0."""
    if not ground_truth:
        return 0.0
    return 1.0 if any(item in ground_truth for item in recommended[:k]) else 0.0


def mrr_at_k(recommended: Sequence[int], ground_truth: set[int], k: int) -> float:
    """Mean Reciprocal Rank@K for the first relevant item in top-K."""
    if not ground_truth:
        return 0.0
    for rank, item in enumerate(recommended[:k], start=1):
        if item in ground_truth:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(recommended: Sequence[int], ground_truth: set[int], k: int) -> float:
    """Binary Normalized Discounted Cumulative Gain@K."""
    if not ground_truth:
        return 0.0
    dcg = 0.0
    for rank, item in enumerate(recommended[:k], start=1):
        if item in ground_truth:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(ground_truth), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def catalog_coverage(
    all_recommendations: Iterable[Sequence[int]], total_items: int, k: int
) -> float:
    """Fraction of the entire item catalog recommended at least once in top-K."""
    if total_items <= 0:
        return 0.0
    unique_items: set[int] = set()
    for recs in all_recommendations:
        unique_items.update(recs[:k])
    return len(unique_items) / total_items


def intra_list_diversity(
    recommended: Sequence[int],
    item_content_vectors: np.ndarray,
    k: int,
) -> float:
    """Average pairwise cosine distance (1 - cos_sim) among top-K items."""
    items = list(recommended[:k])
    if len(items) < 2:
        return 0.0
    vecs = item_content_vectors[items].astype(np.float32, copy=False)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    # Guard zero vectors
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    unit_vecs = vecs / safe_norms
    sim_matrix = unit_vecs @ unit_vecs.T
    n = len(items)
    triu_idx = np.triu_indices(n, k=1)
    # Items with zero vectors get similarity 0 -> distance 1
    pairwise_sim = np.clip(sim_matrix[triu_idx], -1.0, 1.0)
    return float(np.mean(1.0 - pairwise_sim))


def evaluate_recommendations(
    recommendations: Mapping[int, Sequence[int]],
    ground_truth: Mapping[int, set[int]],
    total_items: int,
    item_content_vectors: np.ndarray,
    cold_start_items: set[int] | None = None,
    ks: Sequence[int] = (10, 20),
) -> dict[str, float]:
    """Compute aggregate ranking, coverage, diversity, and cold-start metrics."""
    eval_users = [u for u, gt in ground_truth.items() if gt and u in recommendations]
    if not eval_users:
        raise ValueError("No overlapping users between recommendations and ground truth.")

    results: dict[str, float] = {"n_eval_users": float(len(eval_users))}
    max_k = max(ks)

    for k in ks:
        recalls = [recall_at_k(recommendations[u], ground_truth[u], k) for u in eval_users]
        hits = [hit_rate_at_k(recommendations[u], ground_truth[u], k) for u in eval_users]
        mrrs = [mrr_at_k(recommendations[u], ground_truth[u], k) for u in eval_users]
        ndcgs = [ndcg_at_k(recommendations[u], ground_truth[u], k) for u in eval_users]

        results[f"recall@{k}"] = float(np.mean(recalls))
        results[f"hit_rate@{k}"] = float(np.mean(hits))
        results[f"mrr@{k}"] = float(np.mean(mrrs))
        results[f"ndcg@{k}"] = float(np.mean(ndcgs))

        rec_lists = [recommendations[u] for u in eval_users]
        results[f"catalog_coverage@{k}"] = catalog_coverage(rec_lists, total_items, k)
        ilds = [
            intra_list_diversity(recommendations[u], item_content_vectors, k)
            for u in eval_users
        ]
        results[f"ild@{k}"] = float(np.mean(ilds))

    # Cold-start recall slice: only consider test ground-truth items in cold_start_items
    if cold_start_items:
        cold_users = []
        cold_recalls_20 = []
        cold_recalls_10 = []
        for u in eval_users:
            cold_gt = ground_truth[u] & cold_start_items
            if cold_gt:
                cold_users.append(u)
                cold_recalls_20.append(
                    recall_at_k(recommendations[u], cold_gt, min(20, max_k))
                )
                cold_recalls_10.append(
                    recall_at_k(recommendations[u], cold_gt, min(10, max_k))
                )
        results["n_cold_start_eval_users"] = float(len(cold_users))
        results["cold_start_recall@10"] = (
            float(np.mean(cold_recalls_10)) if cold_users else 0.0
        )
        results["cold_start_recall@20"] = (
            float(np.mean(cold_recalls_20)) if cold_users else 0.0
        )
    else:
        results["n_cold_start_eval_users"] = 0.0
        results["cold_start_recall@10"] = 0.0
        results["cold_start_recall@20"] = 0.0

    return results
