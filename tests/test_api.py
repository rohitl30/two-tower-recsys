"""Tests for FastAPI serving endpoints using TestClient."""

import numpy as np
from fastapi.testclient import TestClient

from recsys.api import RecSysService, create_app
from recsys.models.reranker import FEATURE_NAMES, LTRReranker


def _make_dummy_service() -> RecSysService:
    rng = np.random.default_rng(11)
    n_users, n_items, dim, n_genres = 5, 12, 8, 4

    user_embs = rng.normal(size=(n_users, dim)).astype(np.float32)
    user_embs /= np.linalg.norm(user_embs, axis=1, keepdims=True)
    item_embs = rng.normal(size=(n_items, dim)).astype(np.float32)
    item_embs /= np.linalg.norm(item_embs, axis=1, keepdims=True)

    # Fit tiny reranker
    X = rng.normal(size=(40, len(FEATURE_NAMES))).astype(np.float32)
    y = np.zeros(40, dtype=np.int32)
    y[::8] = 1
    rr = LTRReranker(prefer_lightgbm=False, n_estimators=10, max_depth=2, num_leaves=4, random_state=1)
    rr.fit(X, y, groups=[8] * 5)

    bundle = {
        "dataset_name": "UnitTestDummy",
        "n_users": n_users,
        "n_items": n_items,
        "user_embs": user_embs,
        "item_embs": item_embs,
        "user_id_map": {100 + i: i for i in range(n_users)},
        "item_id_map": {200 + i: i for i in range(n_items)},
        "inv_item_id_map": {i: 200 + i for i in range(n_items)},
        "item_titles": [f"Movie {i}" for i in range(n_items)],
        "genre_names": ["Action", "Comedy", "Drama", "Sci-Fi"],
        "user_content_profile": np.full((n_users, n_genres), 0.25, dtype=np.float32),
        "item_content_vectors": np.eye(n_genres, dtype=np.float32)[np.arange(n_items) % n_genres],
        "train_item_counts": np.arange(1, n_items + 1, dtype=np.int64),
        "train_user_counts": np.full(n_users, 10, dtype=np.int64),
        "item_mean_rating_train": np.full(n_items, 3.8, dtype=np.float32),
        "user_mean_rating_train": np.full(n_users, 3.6, dtype=np.float32),
        "item_recency_norm": np.linspace(0.1, 1.0, n_items, dtype=np.float32),
        "item_release_year": np.full(n_items, 2000.0, dtype=np.float32),
        "cold_start_max_train_count": 3,
        "train_user_items": {0: {0, 1}},
        "reranker": rr,
        "candidate_pool_size": 8,
        "prefer_faiss": False,
        "index_nlist": 4,
        "index_nprobe": 2,
    }
    return RecSysService(bundle)


def test_health_recommend_and_similar_items() -> None:
    app = create_app(service=_make_dummy_service())
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["artifact_loaded"] is True
    assert body["n_items"] == 12

    # Stage 1 retrieval
    r_tt = client.post("/recommend", json={"user_id": 100, "top_k": 5, "stage": "two_tower"})
    assert r_tt.status_code == 200
    d_tt = r_tt.json()
    assert d_tt["stage"] == "two_tower"
    assert len(d_tt["items"]) == 5
    assert d_tt["latency"]["rerank_ms"] == 0.0
    # Seen items 200, 201 must be excluded
    returned_ids = {item["item_id"] for item in d_tt["items"]}
    assert 200 not in returned_ids and 201 not in returned_ids

    # Stage 1 + 2 reranked
    r_rr = client.post("/recommend", json={"user_id": 100, "top_k": 5, "stage": "reranked"})
    assert r_rr.status_code == 200
    d_rr = r_rr.json()
    assert d_rr["stage"] == "reranked"
    assert len(d_rr["items"]) == 5
    assert d_rr["latency"]["total_ms"] >= 0.0

    # Unknown user
    assert client.post("/recommend", json={"user_id": 9999, "top_k": 5}).status_code == 404

    # Similar items
    r_sim = client.get("/similar-items/202?top_k=4")
    assert r_sim.status_code == 200
    d_sim = r_sim.json()
    assert d_sim["item_id"] == 202
    assert len(d_sim["similar_items"]) == 4
    assert all(x["item_id"] != 202 for x in d_sim["similar_items"])

    # Unknown item & bad top_k
    assert client.get("/similar-items/9999").status_code == 404
    assert client.get("/similar-items/202?top_k=0").status_code == 422
