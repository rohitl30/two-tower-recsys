"""Vector retrieval index with optional FAISS-CPU acceleration and exact NumPy fallback."""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np

logger = logging.getLogger(__name__)

try:
    import faiss  # type: ignore

    _FAISS_AVAILABLE = True
except ImportError:
    faiss = None
    _FAISS_AVAILABLE = False


def faiss_available() -> bool:
    """Return True if faiss-cpu is importable in the current environment."""
    return _FAISS_AVAILABLE


class VectorIndex:
    """Inner-product / cosine vector index for L2-normalized item embeddings.

    Uses FAISS (`IndexFlatIP` or `IndexIVFFlat`) when `faiss-cpu` is installed and
    enabled; otherwise falls back transparently to a vectorized NumPy BLAS index.
    """

    def __init__(
        self,
        dim: int,
        prefer_faiss: bool = True,
        index_type: Literal["flat", "ivf"] = "flat",
        nlist: int = 32,
        nprobe: int = 8,
    ) -> None:
        self.dim = dim
        self.index_type = index_type
        self.nlist = nlist
        self.nprobe = nprobe
        self.use_faiss = bool(prefer_faiss and _FAISS_AVAILABLE)
        self.backend_name: str = "numpy_exact_ip"
        self._faiss_index = None
        self._vectors: np.ndarray | None = None

    @staticmethod
    def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return np.ascontiguousarray(arr / norms, dtype=np.float32)

    def build(self, item_embeddings: np.ndarray) -> "VectorIndex":
        """Build the retrieval index over item embeddings (shape: [n_items, dim])."""
        vecs = self._l2_normalize(item_embeddings)
        if vecs.shape[1] != self.dim:
            raise ValueError(f"Expected dim={self.dim}, got {vecs.shape[1]}")
        self._vectors = vecs

        if self.use_faiss and faiss is not None:
            n_items = vecs.shape[0]
            if self.index_type == "ivf" and n_items >= max(self.nlist * 4, 128):
                quantizer = faiss.IndexFlatIP(self.dim)
                idx = faiss.IndexIVFFlat(quantizer, self.dim, self.nlist, faiss.METRIC_INNER_PRODUCT)
                idx.train(vecs)
                idx.add(vecs)
                idx.nprobe = min(self.nprobe, self.nlist)
                self._faiss_index = idx
                self.backend_name = f"faiss_ivf_flat(nlist={self.nlist},nprobe={idx.nprobe})"
            else:
                idx = faiss.IndexFlatIP(self.dim)
                idx.add(vecs)
                self._faiss_index = idx
                self.backend_name = "faiss_flat_ip"
        else:
            self._faiss_index = None
            self.backend_name = "numpy_exact_ip"
        return self

    def search(
        self,
        query_embeddings: np.ndarray,
        top_k: int = 100,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search top-K nearest neighbors by inner product (cosine for unit vectors).

        Args:
            query_embeddings: Array of shape (n_queries, dim) or (dim,).
            top_k: Number of items to retrieve per query.

        Returns:
            (indices, scores) arrays each of shape (n_queries, k).
        """
        if self._vectors is None:
            raise RuntimeError("VectorIndex must be built before searching.")
        q = query_embeddings
        if q.ndim == 1:
            q = q[None, :]
        q = self._l2_normalize(q)
        k = min(int(top_k), self._vectors.shape[0])

        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(q, k)
            return indices.astype(np.int64), scores.astype(np.float32)

        # Vectorized BLAS matrix multiply (fast for catalogs up to ~100K items)
        sim = q @ self._vectors.T  # (n_queries, n_items)
        if k == self._vectors.shape[0]:
            order = np.argsort(-sim, axis=1)
            scores = np.take_along_axis(sim, order, axis=1)
            return order.astype(np.int64), scores.astype(np.float32)

        part = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        part_scores = np.take_along_axis(sim, part, axis=1)
        sub_order = np.argsort(-part_scores, axis=1)
        indices = np.take_along_axis(part, sub_order, axis=1)
        scores = np.take_along_axis(part_scores, sub_order, axis=1)
        return indices.astype(np.int64), scores.astype(np.float32)

    def get_item_vector(self, item_idx: int) -> np.ndarray:
        if self._vectors is None:
            raise RuntimeError("VectorIndex must be built before querying vectors.")
        return self._vectors[item_idx]

    @property
    def n_items(self) -> int:
        return 0 if self._vectors is None else int(self._vectors.shape[0])
