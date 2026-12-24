"""Tests for baselines, Two-Tower neural retrieval model, and VectorIndex."""

import numpy as np
import pytest
import torch
from scipy import sparse

from recsys.models.baselines import PopularityRecommender, SVDRecommender
from recsys.models.index import VectorIndex
from recsys.models.two_tower import TwoTowerModel, train_two_tower


def test_popularity_and_svd_baselines() -> None:
    counts = np.array([1, 10, 5, 20, 3], dtype=np.int64)
    pop = PopularityRecommender().fit(counts)
    items, scores = pop.recommend(0, top_k=3, exclude_items={3})
    assert items == [1, 2, 4]
    assert scores[0] >= scores[1] >= scores[2]

    mat = sparse.csr_matrix(
        np.array(
            [
                [1, 1, 0, 0, 0],
                [1, 0, 1, 0, 0],
                [0, 0, 0, 1, 1],
                [0, 0, 1, 1, 1],
            ],
            dtype=np.float32,
        )
    )
    svd = SVDRecommender(n_components=3, random_state=42).fit(mat)
    rec_items, rec_scores = svd.recommend(0, top_k=2, exclude_items={0, 1})
    assert len(rec_items) == 2
    assert 0 not in rec_items and 1 not in rec_items
    assert rec_scores[0] >= rec_scores[1]


def test_two_tower_normalization_loss_and_step() -> None:
    torch.manual_seed(0)
    model = TwoTowerModel(
        n_users=20,
        n_items=30,
        user_feat_dim=6,
        item_feat_dim=8,
        embedding_dim=16,
        hidden_dim=32,
        temperature=0.1,
    )
    u_ids = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    i_ids = torch.tensor([4, 5, 5, 7], dtype=torch.long)  # duplicate item tests false-neg mask
    u_f = torch.randn(4, 6)
    i_f = torch.randn(4, 8)

    u_vecs, i_vecs = model(u_ids, u_f, i_ids, i_f)
    assert u_vecs.shape == (4, 16)
    assert i_vecs.shape == (4, 16)
    # Embeddings must be L2-normalized
    assert torch.allclose(torch.norm(u_vecs, dim=-1), torch.ones(4), atol=1e-5)
    assert torch.allclose(torch.norm(i_vecs, dim=-1), torch.ones(4), atol=1e-5)

    loss = model.compute_in_batch_infonce_loss(u_vecs, i_vecs, item_ids=i_ids, symmetric=True)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.user_id_emb.weight.grad is not None
    assert model.item_id_emb.weight.grad is not None


def test_two_tower_short_training_loop() -> None:
    rng = np.random.default_rng(42)
    u_idx = rng.integers(0, 12, size=80)
    i_idx = rng.integers(0, 20, size=80)
    u_f = rng.normal(size=(12, 5)).astype(np.float32)
    i_f = rng.normal(size=(20, 6)).astype(np.float32)
    val_gt = {u: {int(rng.integers(0, 20))} for u in range(12)}
    train_seen = {u: set() for u in range(12)}

    model = TwoTowerModel(12, 20, 5, 6, embedding_dim=16, hidden_dim=32)
    hist = train_two_tower(
        model,
        u_idx,
        i_idx,
        u_f,
        i_f,
        val_gt,
        train_seen,
        batch_size=16,
        max_epochs=2,
        early_stopping_patience=2,
        eval_k=5,
        verbose=False,
    )
    assert len(hist.epochs) == 2
    assert all(np.isfinite(x) for x in hist.train_losses)


def test_vector_index_exact_search() -> None:
    vecs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.8, 0.6, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    idx = VectorIndex(dim=3, prefer_faiss=False).build(vecs)
    q = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    found_i, found_s = idx.search(q, top_k=2)
    assert found_i.shape == (1, 2)
    assert found_i[0, 0] == 0
    assert found_i[0, 1] == 2
    assert found_s[0, 0] == pytest.approx(1.0, abs=1e-5)
    assert found_s[0, 1] == pytest.approx(0.8, abs=1e-5)


def test_vector_index_faiss_matches_numpy() -> None:
    from recsys.models.index import faiss_available

    if not faiss_available():
        pytest.skip("faiss-cpu not installed")

    rng = np.random.default_rng(123)
    vecs = rng.normal(size=(64, 16)).astype(np.float32)
    q = rng.normal(size=(5, 16)).astype(np.float32)

    idx_np = VectorIndex(dim=16, prefer_faiss=False).build(vecs)
    idx_fa = VectorIndex(dim=16, prefer_faiss=True).build(vecs)
    assert idx_fa.backend_name == "faiss_flat_ip"

    i_np, s_np = idx_np.search(q, top_k=5)
    i_fa, s_fa = idx_fa.search(q, top_k=5)
    assert np.array_equal(i_np, i_fa)
    assert np.allclose(s_np, s_fa, atol=1e-5)
