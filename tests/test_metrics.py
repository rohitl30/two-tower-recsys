"""Tests for ranking, coverage, diversity, and cold-start metrics."""

import math

import numpy as np
import pytest

from recsys.metrics import (
    catalog_coverage,
    evaluate_recommendations,
    hit_rate_at_k,
    intra_list_diversity,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)


def test_recall_hitrate_mrr_ndcg_exact_values() -> None:
    recs = [10, 2, 3, 5, 1]
    gt = {2, 5}

    assert recall_at_k(recs, gt, k=3) == pytest.approx(0.5)
    assert recall_at_k(recs, gt, k=5) == pytest.approx(1.0)
    assert hit_rate_at_k(recs, gt, k=1) == 0.0
    assert hit_rate_at_k(recs, gt, k=2) == 1.0
    assert mrr_at_k(recs, gt, k=5) == pytest.approx(0.5)  # first hit at rank 2

    # DCG@4 = 1/log2(2+1) + 1/log2(4+1)
    expected_dcg = 1.0 / math.log2(3) + 1.0 / math.log2(5)
    # IDCG@4 = 1/log2(1+1) + 1/log2(2+1)
    expected_idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    assert ndcg_at_k(recs, gt, k=4) == pytest.approx(expected_dcg / expected_idcg)


def test_catalog_coverage() -> None:
    all_recs = [[0, 1, 2], [2, 3, 4]]
    assert catalog_coverage(all_recs, total_items=10, k=3) == pytest.approx(0.5)
    assert catalog_coverage(all_recs, total_items=10, k=2) == pytest.approx(0.4)


def test_intra_list_diversity() -> None:
    # Orthogonal unit vectors -> cosine sim 0 -> ILD = 1.0
    vecs = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    assert intra_list_diversity([0, 1], vecs, k=2) == pytest.approx(1.0)
    # Identical vectors -> cosine sim 1 -> ILD = 0.0
    assert intra_list_diversity([0, 2], vecs, k=2) == pytest.approx(0.0)


def test_evaluate_recommendations_with_cold_start_slice() -> None:
    vecs = np.eye(5, dtype=np.float32)
    recs = {0: [1, 2, 3], 1: [4, 0, 2]}
    gt = {0: {2, 4}, 1: {4}}
    metrics = evaluate_recommendations(
        recs, gt, total_items=5, item_content_vectors=vecs, cold_start_items={4}, ks=(2, 3)
    )
    assert metrics["n_eval_users"] == 2.0
    assert metrics["n_cold_start_eval_users"] == 2.0
    assert metrics["cold_start_recall@10"] == pytest.approx(0.5)  # user 0 missed 4, user 1 hit 4
