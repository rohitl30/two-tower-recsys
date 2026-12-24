"""Tests for Stage-2 LTR feature builder and gradient-boosted reranker."""

import numpy as np

from recsys.models.reranker import FEATURE_NAMES, LTRReranker, build_candidate_features


def test_build_candidate_features_shape_and_values() -> None:
    user_prof = np.array([[0.5, 0.5, 0.0]], dtype=np.float32)
    item_vecs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    cands = np.array([0, 1, 2], dtype=np.int64)
    scores = np.array([0.9, 0.5, 0.2], dtype=np.float32)

    X = build_candidate_features(
        user_idx=0,
        candidate_items=cands,
        candidate_scores=scores,
        user_content_profile=user_prof,
        item_content_vectors=item_vecs,
        train_item_counts=np.array([100, 3, 25], dtype=np.int64),
        train_user_counts=np.array([40], dtype=np.int64),
        item_mean_rating=np.array([4.2, 3.0, 3.8], dtype=np.float32),
        user_mean_rating=np.array([3.5], dtype=np.float32),
        item_recency_norm=np.array([0.9, 0.2, 0.6], dtype=np.float32),
        item_release_year=np.array([1997.0, 1990.0, 1995.0], dtype=np.float32),
        cold_start_max_count=10,
    )
    assert X.shape == (3, len(FEATURE_NAMES))
    assert not np.isnan(X).any()
    assert not np.isinf(X).any()

    col_idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
    assert X[0, col_idx["tt_rank"]] == 1.0
    assert X[2, col_idx["tt_rank"]] == 3.0
    assert X[0, col_idx["tt_gap_top1"]] == 0.0
    assert X[1, col_idx["item_is_cold_start"]] == 1.0
    assert X[0, col_idx["item_is_cold_start"]] == 0.0
    assert X[1, col_idx["genre_dot"]] == 0.0
    assert X[2, col_idx["genre_dot"]] == 1.0


def test_ltr_reranker_fit_and_rerank() -> None:
    rng = np.random.default_rng(7)
    n_groups = 12
    g_size = 10
    X = rng.normal(size=(n_groups * g_size, len(FEATURE_NAMES))).astype(np.float32)
    y = np.zeros(n_groups * g_size, dtype=np.int32)
    # Positive rows strongly correlated with feature 0 (tt_score)
    for g in range(n_groups):
        pos = g * g_size
        X[pos, 0] = 3.5
        y[pos] = 1
    groups = [g_size] * n_groups

    rr = LTRReranker(prefer_lightgbm=False, n_estimators=25, max_depth=3, num_leaves=7, random_state=7)
    rr.fit(X, y, groups=groups)

    cand_items = np.arange(10, 20, dtype=np.int64)
    ranked, scores = rr.rerank(cand_items, X[:10], top_k=5)
    assert len(ranked) == 5
    assert len(scores) == 5
    assert ranked[0] == 10
    assert scores[0] >= scores[-1]


def test_ltr_reranker_lightgbm_backend() -> None:
    import pytest

    from recsys.models.reranker import lightgbm_available

    if not lightgbm_available():
        pytest.skip("lightgbm not installed")

    rng = np.random.default_rng(19)
    n_groups = 12
    g_size = 10
    X = rng.normal(size=(n_groups * g_size, len(FEATURE_NAMES))).astype(np.float32)
    y = np.zeros(n_groups * g_size, dtype=np.int32)
    for g in range(n_groups):
        pos = g * g_size
        X[pos, 0] = 3.5
        y[pos] = 1
    groups = [g_size] * n_groups

    rr = LTRReranker(prefer_lightgbm=True, n_estimators=30, max_depth=3, num_leaves=7, random_state=19)
    rr.fit(X, y, groups=groups)
    assert rr.backend_name == "lightgbm_lambdarank"
    ranked, _ = rr.rerank(np.arange(10, 20, dtype=np.int64), X[:10], top_k=3)
    assert len(ranked) == 3
    assert ranked[0] == 10
