"""FastAPI serving layer for Two-Stage Recommendation System."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from recsys.models.index import VectorIndex
from recsys.models.reranker import build_candidate_features


class RecommendRequest(BaseModel):
    user_id: int = Field(..., description="Raw dataset user ID")
    top_k: int = Field(10, ge=1, le=100, description="Number of items to return")
    stage: Literal["two_tower", "reranked"] = Field(
        "reranked",
        description="Serve raw Stage-1 Two-Tower retrieval or Stage-1+2 LTR reranked slate",
    )
    exclude_seen: bool = Field(True, description="Filter out items the user interacted with in train")


class RecommendedItem(BaseModel):
    item_id: int
    title: str
    score: float
    genres: list[str]
    rank: int


class LatencyBreakdown(BaseModel):
    retrieval_ms: float
    rerank_ms: float
    total_ms: float


class RecommendResponse(BaseModel):
    user_id: int
    stage: str
    items: list[RecommendedItem]
    latency: LatencyBreakdown
    backends: dict[str, str]


class SimilarItemsResponse(BaseModel):
    item_id: int
    title: str
    similar_items: list[RecommendedItem]
    latency_ms: float


class RecSysService:
    """In-memory serving wrapper around the trained Two-Tower + Index + LTR artifacts."""

    def __init__(self, bundle: dict[str, Any]) -> None:
        self.bundle = bundle
        self.dataset_name: str = bundle["dataset_name"]
        self.user_embs: np.ndarray = bundle["user_embs"]
        self.item_embs: np.ndarray = bundle["item_embs"]
        self.user_id_map: dict[int, int] = bundle["user_id_map"]
        self.item_id_map: dict[int, int] = bundle["item_id_map"]
        self.inv_item_id_map: dict[int, int] = bundle["inv_item_id_map"]
        self.item_titles: list[str] = bundle["item_titles"]
        self.genre_names: list[str] = bundle["genre_names"]
        self.item_content_vectors: np.ndarray = bundle["item_content_vectors"]
        self.reranker = bundle["reranker"]
        self.candidate_pool_size: int = int(bundle["candidate_pool_size"])

        self.index = VectorIndex(
            dim=int(self.item_embs.shape[1]),
            prefer_faiss=bool(bundle.get("prefer_faiss", True)),
            nlist=int(bundle.get("index_nlist", 32)),
            nprobe=int(bundle.get("index_nprobe", 8)),
        ).build(self.item_embs)

    def _item_genres(self, item_idx: int) -> list[str]:
        flags = self.item_content_vectors[item_idx]
        return [self.genre_names[j] for j in range(len(self.genre_names)) if flags[j] > 0.5]

    def recommend(self, req: RecommendRequest) -> RecommendResponse:
        if req.user_id not in self.user_id_map:
            raise HTTPException(status_code=404, detail=f"Unknown user_id: {req.user_id}")

        u_idx = self.user_id_map[req.user_id]
        exclude = self.bundle["train_user_items"].get(u_idx, set()) if req.exclude_seen else set()
        pool = max(self.candidate_pool_size, req.top_k) if req.stage == "reranked" else req.top_k

        t_start = time.perf_counter()
        fetch_k = min(self.index.n_items, pool + len(exclude))
        idxs, scores = self.index.search(self.user_embs[u_idx], top_k=fetch_k)

        cand_items: list[int] = []
        cand_scores: list[float] = []
        for i, s in zip(idxs[0], scores[0]):
            item_i = int(i)
            if item_i not in exclude:
                cand_items.append(item_i)
                cand_scores.append(float(s))
                if len(cand_items) >= pool:
                    break
        t_ret = time.perf_counter()

        rerank_ms = 0.0
        if req.stage == "reranked" and cand_items:
            c_arr = np.asarray(cand_items, dtype=np.int64)
            s_arr = np.asarray(cand_scores, dtype=np.float32)
            feats = build_candidate_features(
                user_idx=u_idx,
                candidate_items=c_arr,
                candidate_scores=s_arr,
                user_content_profile=self.bundle["user_content_profile"],
                item_content_vectors=self.item_content_vectors,
                train_item_counts=self.bundle["train_item_counts"],
                train_user_counts=self.bundle["train_user_counts"],
                item_mean_rating=self.bundle["item_mean_rating_train"],
                user_mean_rating=self.bundle["user_mean_rating_train"],
                item_recency_norm=self.bundle["item_recency_norm"],
                item_release_year=self.bundle["item_release_year"],
                cold_start_max_count=int(self.bundle["cold_start_max_train_count"]),
            )
            final_items, final_scores = self.reranker.rerank(c_arr, feats, top_k=req.top_k)
            rerank_ms = (time.perf_counter() - t_ret) * 1000.0
        else:
            final_items = cand_items[: req.top_k]
            final_scores = cand_scores[: req.top_k]

        retrieval_ms = (t_ret - t_start) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        rec_items = [
            RecommendedItem(
                item_id=self.inv_item_id_map[i],
                title=self.item_titles[i],
                score=round(s, 6),
                genres=self._item_genres(i),
                rank=rank,
            )
            for rank, (i, s) in enumerate(zip(final_items, final_scores), start=1)
        ]

        return RecommendResponse(
            user_id=req.user_id,
            stage=req.stage,
            items=rec_items,
            latency=LatencyBreakdown(
                retrieval_ms=round(retrieval_ms, 3),
                rerank_ms=round(rerank_ms, 3),
                total_ms=round(total_ms, 3),
            ),
            backends={
                "vector_index": self.index.backend_name,
                "reranker": self.reranker.backend_name,
            },
        )

    def similar_items(self, raw_item_id: int, top_k: int = 10) -> SimilarItemsResponse:
        if raw_item_id not in self.item_id_map:
            raise HTTPException(status_code=404, detail=f"Unknown item_id: {raw_item_id}")

        item_idx = self.item_id_map[raw_item_id]
        t0 = time.perf_counter()
        q = self.index.get_item_vector(item_idx)
        idxs, scores = self.index.search(q, top_k=min(self.index.n_items, top_k + 1))

        out: list[RecommendedItem] = []
        rank = 1
        for i, s in zip(idxs[0], scores[0]):
            ii = int(i)
            if ii == item_idx:
                continue
            out.append(
                RecommendedItem(
                    item_id=self.inv_item_id_map[ii],
                    title=self.item_titles[ii],
                    score=round(float(s), 6),
                    genres=self._item_genres(ii),
                    rank=rank,
                )
            )
            rank += 1
            if len(out) >= top_k:
                break

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return SimilarItemsResponse(
            item_id=raw_item_id,
            title=self.item_titles[item_idx],
            similar_items=out,
            latency_ms=round(latency_ms, 3),
        )


def create_app(bundle_path: str | Path | None = None, service: RecSysService | None = None) -> FastAPI:
    """Create FastAPI app with optional injected RecSysService (handy for tests)."""
    application = FastAPI(
        title="Two-Tower RecSys API",
        version="0.1.0",
        description="Two-stage recommender serving API: PyTorch Two-Tower retrieval + LTR reranking.",
    )
    state: dict[str, RecSysService | None] = {"service": service}
    resolved_path = Path(bundle_path or os.getenv("RECSYS_BUNDLE_PATH", "artifacts/serving_bundle.joblib"))

    def get_service() -> RecSysService:
        if state["service"] is None:
            if not resolved_path.exists():
                raise HTTPException(
                    status_code=503,
                    detail=f"Model artifact not found at {resolved_path}. Run `python -m recsys.evals` first.",
                )
            loaded = joblib.load(resolved_path)
            state["service"] = RecSysService(loaded)
        return state["service"]

    @application.get("/health")
    def health() -> dict[str, Any]:
        loaded = state["service"] is not None
        info: dict[str, Any] = {
            "status": "ok",
            "artifact_loaded": loaded,
            "artifact_path": str(resolved_path),
            "artifact_exists": resolved_path.exists(),
        }
        if state["service"] is not None:
            svc = state["service"]
            info.update({
                "dataset": svc.dataset_name,
                "n_users": len(svc.user_id_map),
                "n_items": len(svc.item_id_map),
                "vector_index": svc.index.backend_name,
                "reranker": svc.reranker.backend_name,
            })
        return info

    @application.post("/recommend", response_model=RecommendResponse)
    def recommend(req: RecommendRequest) -> RecommendResponse:
        return get_service().recommend(req)

    @application.get("/similar-items/{item_id}", response_model=SimilarItemsResponse)
    def similar_items(item_id: int, top_k: int = 10) -> SimilarItemsResponse:
        if top_k < 1 or top_k > 100:
            raise HTTPException(status_code=422, detail="top_k must be between 1 and 100")
        return get_service().similar_items(item_id, top_k=top_k)

    return application


app = create_app()
