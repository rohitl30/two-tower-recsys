"""Stage-2 Learning-to-Rank (LTR) reranker using LightGBM or HistGradientBoosting."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

logger = logging.getLogger(__name__)

try:
    import lightgbm as lgb  # type: ignore

    _LGB_AVAILABLE = True
except ImportError:
    lgb = None
    _LGB_AVAILABLE = False

FEATURE_NAMES = [
    "tt_score",
    "tt_rank",
    "tt_rank_inv",
    "tt_zscore",
    "tt_gap_top1",
    "tt_gap_mean",
    "genre_dot",
    "genre_cosine",
    "item_pop_log",
    "item_pop_share",
    "item_mean_rating",
    "item_recency",
    "item_release_year",
    "item_is_cold_start",
    "user_hist_len_log",
    "user_mean_rating",
    "rating_diff",
    "pop_x_tt_score",
]


def lightgbm_available() -> bool:
    """Return True if lightgbm is importable in the current environment."""
    return _LGB_AVAILABLE


def build_candidate_features(
    user_idx: int,
    candidate_items: np.ndarray,
    candidate_scores: np.ndarray,
    user_content_profile: np.ndarray,
    item_content_vectors: np.ndarray,
    train_item_counts: np.ndarray,
    train_user_counts: np.ndarray,
    item_mean_rating: np.ndarray,
    user_mean_rating: np.ndarray,
    item_recency_norm: np.ndarray,
    item_release_year: np.ndarray,
    cold_start_max_count: int = 15,
) -> np.ndarray:
    """Build Stage-2 cross-features for one user's Stage-1 candidate slate.

    Returns array of shape (len(candidate_items), len(FEATURE_NAMES)) float32.
    """
    n = len(candidate_items)
    if n == 0:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)

    scores = candidate_scores.astype(np.float32, copy=False)
    ranks = np.arange(1, n + 1, dtype=np.float32)
    rank_inv = 1.0 / ranks

    s_mean = float(scores.mean())
    s_std = float(scores.std())
    s_max = float(scores.max())
    zscore = (scores - s_mean) / (s_std if s_std > 1e-6 else 1.0)
    gap_top1 = scores - s_max
    gap_mean = scores - s_mean

    u_prof = user_content_profile[user_idx]  # (n_genres,)
    i_vecs = item_content_vectors[candidate_items]  # (n, n_genres)
    genre_dot = (i_vecs @ u_prof).astype(np.float32)
    u_norm = float(np.linalg.norm(u_prof))
    i_norms = np.linalg.norm(i_vecs, axis=1)
    denom = np.where((u_norm * i_norms) > 1e-8, u_norm * i_norms, 1.0)
    genre_cosine = (genre_dot / denom).astype(np.float32)

    counts = train_item_counts[candidate_items].astype(np.float32)
    max_cnt = float(max(train_item_counts.max(), 1))
    item_pop_log = np.log1p(counts)
    item_pop_share = counts / max_cnt
    item_rat = item_mean_rating[candidate_items].astype(np.float32)
    item_rec = item_recency_norm[candidate_items].astype(np.float32)
    item_yr = item_release_year[candidate_items].astype(np.float32)
    is_cold = (counts <= cold_start_max_count).astype(np.float32)

    u_hist_log = np.full(n, float(np.log1p(train_user_counts[user_idx])), dtype=np.float32)
    u_rat = np.full(n, float(user_mean_rating[user_idx]), dtype=np.float32)
    rating_diff = item_rat - u_rat
    pop_x_tt = item_pop_log * scores

    feats = np.column_stack([
        scores,
        ranks,
        rank_inv,
        zscore,
        gap_top1,
        gap_mean,
        genre_dot,
        genre_cosine,
        item_pop_log,
        item_pop_share,
        item_rat,
        item_rec,
        item_yr,
        is_cold,
        u_hist_log,
        u_rat,
        rating_diff,
        pop_x_tt,
    ]).astype(np.float32)
    return feats


class LTRReranker:
    """Gradient-boosted Stage-2 reranker over Stage-1 Two-Tower candidates.

    Prefers LightGBM (`LGBMRanker` / lambdarank) when installed, falling back to
    `scikit-learn`'s `HistGradientBoostingClassifier` with balanced class weights.
    """

    def __init__(
        self,
        prefer_lightgbm: bool = True,
        n_estimators: int = 220,
        learning_rate: float = 0.05,
        max_depth: int = 6,
        num_leaves: int = 31,
        random_state: int = 42,
    ) -> None:
        self.prefer_lightgbm = prefer_lightgbm
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.random_state = random_state
        self.use_lightgbm = bool(prefer_lightgbm and _LGB_AVAILABLE)
        self.backend_name: str = "lightgbm_lambdarank" if self.use_lightgbm else "sklearn_hgb_classifier"
        self._model: Any = None
        self.feature_names: list[str] = list(FEATURE_NAMES)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: list[int] | None = None,
    ) -> "LTRReranker":
        if X.shape[0] == 0:
            raise ValueError("Training feature matrix X is empty.")

        if self.use_lightgbm and lgb is not None and groups is not None:
            model = lgb.LGBMRanker(
                objective="lambdarank",
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                num_leaves=self.num_leaves,
                subsample=0.85,
                colsample_bytree=0.85,
                min_child_samples=20,
                random_state=self.random_state,
                verbose=-1,
            )
            model.fit(X, y, group=groups)
            self._model = model
            self.backend_name = "lightgbm_lambdarank"
        else:
            model = HistGradientBoostingClassifier(
                max_iter=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                max_leaf_nodes=self.num_leaves,
                min_samples_leaf=25,
                l2_regularization=1.0,
                class_weight="balanced",
                random_state=self.random_state,
            )
            model.fit(X, y.astype(int))
            self._model = model
            self.backend_name = "sklearn_hgb_classifier"
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Predict ranking scores for candidate feature rows."""
        if self._model is None:
            raise RuntimeError("LTRReranker must be fitted before calling score.")
        if X.shape[0] == 0:
            return np.zeros((0,), dtype=np.float32)
        if self.backend_name == "lightgbm_lambdarank":
            return np.asarray(self._model.predict(X), dtype=np.float32)
        return np.asarray(self._model.predict_proba(X)[:, 1], dtype=np.float32)

    def rerank(
        self,
        candidate_items: np.ndarray,
        X: np.ndarray,
        top_k: int = 20,
    ) -> tuple[list[int], list[float]]:
        """Score and sort Stage-1 candidates, returning top-K items and scores."""
        if len(candidate_items) == 0:
            return [], []
        scores = self.score(X)
        k = min(top_k, len(candidate_items))
        order = np.argsort(-scores)[:k]
        return [int(candidate_items[i]) for i in order], [float(scores[i]) for i in order]
