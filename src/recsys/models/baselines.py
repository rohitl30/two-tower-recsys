"""Baseline recommendation models: Popularity and TruncatedSVD Collaborative Filtering."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD


class PopularityRecommender:
    """Non-personalized baseline ranking items by training interaction count."""

    def __init__(self) -> None:
        self.item_scores_: np.ndarray | None = None
        self.sorted_items_: np.ndarray | None = None

    def fit(self, train_item_counts: np.ndarray, item_mean_rating: np.ndarray | None = None) -> "PopularityRecommender":
        counts = train_item_counts.astype(np.float64)
        # Deterministic tie-breaking using smoothed mean rating when provided
        if item_mean_rating is not None:
            scores = counts + 1e-4 * item_mean_rating.astype(np.float64)
        else:
            scores = counts
        self.item_scores_ = scores.astype(np.float32)
        self.sorted_items_ = np.argsort(-scores, kind="mergesort").astype(np.int64)
        return self

    def recommend(
        self,
        user_idx: int,
        top_k: int = 20,
        exclude_items: set[int] | None = None,
    ) -> tuple[list[int], list[float]]:
        if self.sorted_items_ is None or self.item_scores_ is None:
            raise RuntimeError("PopularityRecommender must be fitted before calling recommend.")
        excluded = exclude_items or set()
        items: list[int] = []
        scores: list[float] = []
        for idx in self.sorted_items_:
            i = int(idx)
            if i not in excluded:
                items.append(i)
                scores.append(float(self.item_scores_[i]))
                if len(items) >= top_k:
                    break
        return items, scores

    def recommend_all(
        self,
        n_users: int,
        top_k: int = 20,
        seen_by_user: dict[int, set[int]] | None = None,
    ) -> dict[int, list[int]]:
        recs: dict[int, list[int]] = {}
        seen_map = seen_by_user or {}
        for u in range(n_users):
            items, _ = self.recommend(u, top_k=top_k, exclude_items=seen_map.get(u))
            recs[u] = items
        return recs


class SVDRecommender:
    """Implicit-feedback matrix factorization baseline using TruncatedSVD."""

    def __init__(self, n_components: int = 64, random_state: int = 42) -> None:
        self.n_components = n_components
        self.random_state = random_state
        self.user_factors_: np.ndarray | None = None
        self.item_factors_: np.ndarray | None = None

    def fit(self, interaction_matrix: sparse.csr_matrix) -> "SVDRecommender":
        n_users, n_items = interaction_matrix.shape
        k = min(self.n_components, max(2, min(n_users, n_items) - 1))
        svd = TruncatedSVD(n_components=k, random_state=self.random_state)
        user_proj = svd.fit_transform(interaction_matrix).astype(np.float32)
        # Keep singular values split across user/item factors: U*sqrt(S), V*sqrt(S)
        s = np.maximum(svd.singular_values_.astype(np.float32), 1e-8)
        sqrt_s = np.sqrt(s)
        self.user_factors_ = (user_proj / sqrt_s[None, :]).astype(np.float32)
        self.item_factors_ = (svd.components_.T * sqrt_s[None, :]).astype(np.float32)
        return self

    def score_user(self, user_idx: int) -> np.ndarray:
        if self.user_factors_ is None or self.item_factors_ is None:
            raise RuntimeError("SVDRecommender must be fitted before scoring.")
        return self.item_factors_ @ self.user_factors_[user_idx]

    def recommend(
        self,
        user_idx: int,
        top_k: int = 20,
        exclude_items: set[int] | None = None,
    ) -> tuple[list[int], list[float]]:
        scores = self.score_user(user_idx).copy()
        if exclude_items:
            idx = np.fromiter(exclude_items, dtype=np.int64)
            scores[idx] = -np.inf
        k = min(top_k, len(scores))
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [int(i) for i in top_idx], [float(scores[i]) for i in top_idx]

    def recommend_all(
        self,
        user_indices: list[int],
        top_k: int = 20,
        seen_by_user: dict[int, set[int]] | None = None,
    ) -> dict[int, list[int]]:
        if self.user_factors_ is None or self.item_factors_ is None:
            raise RuntimeError("SVDRecommender must be fitted before calling recommend_all.")
        seen_map = seen_by_user or {}
        score_mat = self.user_factors_[user_indices] @ self.item_factors_.T
        recs: dict[int, list[int]] = {}
        n_items = score_mat.shape[1]
        k = min(top_k, n_items)
        for row_i, u in enumerate(user_indices):
            row = score_mat[row_i]
            ex = seen_map.get(u)
            if ex:
                row[list(ex)] = -np.inf
            top_idx = np.argpartition(-row, k - 1)[:k]
            top_idx = top_idx[np.argsort(-row[top_idx])]
            recs[u] = [int(i) for i in top_idx]
        return recs
