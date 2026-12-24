"""End-to-end training, evaluation, latency benchmarking, and chart generation."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from recsys.config import load_config, set_seed
from recsys.data import RecSysDataset, build_dataset
from recsys.metrics import evaluate_recommendations
from recsys.models.baselines import PopularityRecommender, SVDRecommender
from recsys.models.index import VectorIndex
from recsys.models.reranker import LTRReranker, build_candidate_features
from recsys.models.two_tower import TwoTowerModel, train_two_tower

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _retrieve_filtered_candidates(
    user_embs: np.ndarray,
    index: VectorIndex,
    user_idx: int,
    pool_size: int,
    exclude_items: set[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Retrieve top-`pool_size` unseen items from the vector index for a user."""
    fetch_k = min(index.n_items, pool_size + len(exclude_items))
    idxs, scores = index.search(user_embs[user_idx], top_k=fetch_k)
    cand_items: list[int] = []
    cand_scores: list[float] = []
    for i, s in zip(idxs[0], scores[0]):
        item_i = int(i)
        if item_i not in exclude_items:
            cand_items.append(item_i)
            cand_scores.append(float(s))
            if len(cand_items) >= pool_size:
                break
    return np.asarray(cand_items, dtype=np.int64), np.asarray(cand_scores, dtype=np.float32)


def _build_reranker_train_data(
    ds: RecSysDataset,
    user_embs: np.ndarray,
    item_embs: np.ndarray,
    index: VectorIndex,
    candidate_pool_size: int,
    neg_per_pos: int,
    max_train_users: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Build Stage-2 LTR training rows strictly from validation targets & train features.

    Test interactions (`ds.test_user_items`) are never touched here.
    """
    rng = np.random.default_rng(seed)
    val_users = sorted(ds.val_user_items.keys())
    if max_train_users > 0 and len(val_users) > max_train_users:
        val_users = sorted(rng.choice(val_users, size=max_train_users, replace=False).tolist())

    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    groups: list[int] = []

    for u in val_users:
        pos_items = ds.val_user_items[u]
        if not pos_items:
            continue
        seen = ds.train_user_items.get(u, set())
        cand_items, cand_scores = _retrieve_filtered_candidates(
            user_embs, index, u, pool_size=candidate_pool_size, exclude_items=seen
        )
        cand_list = cand_items.tolist()
        score_list = cand_scores.tolist()
        cand_set = set(cand_list)

        # Ensure validation positive is present in training slate for clean supervision
        # (At test time, ONLY untouched Stage-1 candidates are ever scored!)
        for pos in pos_items:
            if pos not in cand_set and pos not in seen:
                pos_score = float(user_embs[u] @ item_embs[pos])
                cand_list.append(int(pos))
                score_list.append(pos_score)
                cand_set.add(int(pos))

        cand_arr = np.asarray(cand_list, dtype=np.int64)
        score_arr = np.asarray(score_list, dtype=np.float32)
        order = np.argsort(-score_arr)
        cand_arr = cand_arr[order]
        score_arr = score_arr[order]

        labels = np.array([1 if int(i) in pos_items else 0 for i in cand_arr], dtype=np.int32)
        if labels.sum() == 0:
            continue

        # Subsample hard negatives if pool is large to balance speed and focus
        pos_idx = np.where(labels == 1)[0]
        neg_idx = np.where(labels == 0)[0]
        max_negs = neg_per_pos * len(pos_idx)
        if len(neg_idx) > max_negs:
            # Keep half top hard negatives + half random from the rest of the slate
            hard_k = max_negs // 2
            hard_neg = neg_idx[:hard_k]
            rem_neg = neg_idx[hard_k:]
            rand_neg = rng.choice(rem_neg, size=max_negs - hard_k, replace=False)
            keep_idx = np.sort(np.concatenate([pos_idx, hard_neg, rand_neg]))
        else:
            keep_idx = np.arange(len(cand_arr))

        # Compute slate features on full ordered slate so tt_rank / zscore reflect real pool
        feats_full = build_candidate_features(
            user_idx=u,
            candidate_items=cand_arr,
            candidate_scores=score_arr,
            user_content_profile=ds.user_content_profile,
            item_content_vectors=ds.item_content_vectors,
            train_item_counts=ds.train_item_counts,
            train_user_counts=ds.train_user_counts,
            item_mean_rating=ds.item_mean_rating_train,
            user_mean_rating=ds.user_mean_rating_train,
            item_recency_norm=ds.item_recency_norm,
            item_release_year=ds.item_release_year,
            cold_start_max_count=ds.cold_start_max_train_count,
        )
        X_parts.append(feats_full[keep_idx])
        y_parts.append(labels[keep_idx])
        groups.append(int(len(keep_idx)))

    if not X_parts:
        raise RuntimeError("Failed to build non-empty Stage-2 reranker training set.")
    return np.vstack(X_parts).astype(np.float32), np.concatenate(y_parts).astype(np.int32), groups


def _measure_latency_ms(fn, sample_users: list[int]) -> dict[str, float]:
    """Measure per-query serving latency distribution (P50, P95, mean) in ms."""
    # Warmup
    for u in sample_users[: min(10, len(sample_users))]:
        fn(u)
    timings: list[float] = []
    for u in sample_users:
        t0 = time.perf_counter()
        fn(u)
        timings.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(timings, dtype=np.float64)
    return {
        "latency_p50_ms": float(np.percentile(arr, 50)),
        "latency_p95_ms": float(np.percentile(arr, 95)),
        "latency_mean_ms": float(np.mean(arr)),
    }


def _plot_training_curves(history: dict[str, Any], out_path: Path) -> None:
    """Plot Two-Tower train InfoNCE loss and validation Recall@K per epoch."""
    epochs = history["epochs"]
    losses = history["train_losses"]
    val_rec = history["val_recall_at_k"]
    best_ep = history["best_epoch"]
    eval_k = history["eval_k"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    fig.patch.set_facecolor("white")

    ax1.plot(epochs, losses, color="#1f4e79", marker="o", linewidth=2.2, markersize=4.5, label="InfoNCE Train Loss")
    ax1.axvline(best_ep, color="#d95f02", linestyle="--", linewidth=1.4, label=f"Best Epoch ({best_ep})")
    ax1.set_title("Two-Tower Training Loss (In-Batch InfoNCE)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend(frameon=False)

    ax2.plot(epochs, val_rec, color="#2a9d8f", marker="s", linewidth=2.2, markersize=4.5, label=f"Val Recall@{eval_k}")
    ax2.axvline(best_ep, color="#d95f02", linestyle="--", linewidth=1.4, label=f"Best ({history['best_val_recall']:.4f})")
    ax2.scatter([best_ep], [history["best_val_recall"]], color="#d95f02", s=55, zorder=5)
    ax2.set_title(f"Validation Recall@{eval_k} (Early Stopping)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel(f"Recall@{eval_k}")
    ax2.legend(frameon=False)

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    plt.close(fig)


def _plot_model_comparison(df_summary: pd.DataFrame, dataset_name: str, out_path: Path) -> None:
    """Grouped bar chart comparing all 4 systems on Recall@10, NDCG@10, HitRate@10, MRR@10."""
    metrics = [
        ("recall@10", "Recall@10"),
        ("ndcg@10", "NDCG@10"),
        ("hit_rate@10", "HitRate@10"),
        ("mrr@10", "MRR@10"),
    ]
    model_labels = {
        "popularity": "Popularity",
        "svd_cf": "SVD CF",
        "two_tower_retrieval": "Two-Tower\n(Stage 1)",
        "two_tower_plus_ltr": "Two-Tower + LTR\n(Stage 1+2)",
    }
    colors = ["#8c96a5", "#4c78a8", "#2a9d8f", "#e76f51"]

    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=160)
    fig.patch.set_facecolor("white")

    x = np.arange(len(metrics))
    n_models = len(df_summary)
    width = 0.19

    for idx, row in df_summary.iterrows():
        m_key = row["model"]
        vals = [float(row[m_col]) for m_col, _ in metrics]
        offset = (idx - (n_models - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width=width, label=model_labels.get(m_key, m_key), color=colors[idx % len(colors)], edgecolor="white", linewidth=0.7)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.003,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#222222",
                rotation=0,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics], fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Score (Higher is Better)", fontsize=10)
    ax.set_title(f"Ranking Performance Comparison — {dataset_name} (Chronological Holdout)", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_ylim(0, max(0.05, float(df_summary[[m for m, _ in metrics]].max().max()) * 1.24))
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.10))
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    fig.tight_layout(pad=1.8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    plt.close(fig)


def _plot_diversity_coverage_tradeoff(df_summary: pd.DataFrame, dataset_name: str, out_path: Path) -> None:
    """Two-panel plot: Catalog Coverage@10 vs NDCG@10 scatter + Cold-Start Recall@20 bars."""
    model_labels = {
        "popularity": "Popularity",
        "svd_cf": "SVD CF",
        "two_tower_retrieval": "Two-Tower (S1)",
        "two_tower_plus_ltr": "Two-Tower + LTR",
    }
    colors = ["#8c96a5", "#4c78a8", "#2a9d8f", "#e76f51"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel 1: Catalog Coverage vs NDCG@10 (bubble size = ILD@10)
    for idx, row in df_summary.iterrows():
        cov = float(row["catalog_coverage@10"]) * 100.0
        ndcg = float(row["ndcg@10"])
        ild = float(row["ild@10"])
        label = model_labels.get(row["model"], row["model"])
        size = max(120, ild * 420)
        ax1.scatter(cov, ndcg, s=size, color=colors[idx % len(colors)], alpha=0.90, edgecolor="#222222", linewidth=0.9, zorder=4)
        ax1.annotate(
            f"{label}\n(ILD={ild:.2f})",
            xy=(cov, ndcg),
            xytext=(8, 6 if idx % 2 == 0 else -18),
            textcoords="offset points",
            fontsize=8.2,
            color="#222222",
        )

    ax1.set_title("Coverage vs. Relevance Trade-off\n(Bubble Size ∝ Intra-List Diversity)", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xlabel("Catalog Coverage@10 (%)")
    ax1.set_ylabel("NDCG@10")
    ax1.margins(x=0.22, y=0.22)
    ax1.grid(alpha=0.25)

    # Panel 2: Cold-Start Recall@20
    labels = [model_labels.get(m, m) for m in df_summary["model"]]
    cold_vals = df_summary["cold_start_recall@20"].astype(float).tolist()
    bars = ax2.bar(labels, cold_vals, color=colors[: len(labels)], width=0.58, edgecolor="white")
    for bar, v in zip(bars, cold_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002, f"{v:.4f}", ha="center", va="bottom", fontsize=8.8)
    ax2.set_title(f"Cold-Start Item Recall@20\n({dataset_name})", fontsize=11, fontweight="bold", pad=10)
    ax2.set_ylabel("Cold-Start Recall@20")
    ax2.set_ylim(0, max(0.02, max(cold_vals) * 1.28))
    ax2.tick_params(axis="x", labelsize=8.8)
    ax2.grid(axis="y", alpha=0.25)
    ax2.set_axisbelow(True)

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    plt.close(fig)


def run_benchmark(config_path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """Run full data load, training, evaluation, artifact saving, and plotting."""
    cfg = load_config(config_path)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    results_dir = Path(cfg["evaluation"]["results_dir"])
    charts_dir = Path(cfg["evaluation"]["charts_dir"])
    artifacts_dir = Path(cfg["evaluation"]["artifacts_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    ks = [int(k) for k in cfg["evaluation"]["ks"]]
    max_k = max(ks)
    latency_n = int(cfg["evaluation"].get("latency_sample_users", 200))

    logger.info("Loading dataset...")
    ds = build_dataset(cfg)
    logger.info(
        "Dataset ready: %s | users=%d | items=%d | train=%d | val=%d | test=%d | cold_items=%d (zero_train=%d)",
        ds.dataset_name,
        ds.n_users,
        ds.n_items,
        ds.metadata["n_train_interactions"],
        ds.metadata["n_val_interactions"],
        ds.metadata["n_test_interactions"],
        ds.metadata["n_cold_start_items"],
        ds.metadata["n_zero_train_items"],
    )

    test_users = sorted(ds.test_user_items.keys())
    # Exclude train + val interactions when evaluating on test (strict no-repeat seen items)
    seen_for_test: dict[int, set[int]] = {
        u: set(ds.train_user_items.get(u, set())) | set(ds.val_user_items.get(u, set()))
        for u in test_users
    }
    rng = np.random.default_rng(seed)
    latency_users = sorted(
        rng.choice(test_users, size=min(latency_n, len(test_users)), replace=False).tolist()
    )

    summary_rows: list[dict[str, Any]] = []
    timings: dict[str, float] = {}

    # 1. Popularity Baseline
    logger.info("Training Baseline 1: Popularity...")
    t0 = time.perf_counter()
    pop_model = PopularityRecommender().fit(ds.train_item_counts, ds.item_mean_rating_train)
    timings["popularity_train_s"] = round(time.perf_counter() - t0, 3)
    pop_recs = {
        u: pop_model.recommend(u, top_k=max_k, exclude_items=seen_for_test[u])[0]
        for u in test_users
    }
    pop_metrics = evaluate_recommendations(
        pop_recs, ds.test_user_items, ds.n_items, ds.item_content_vectors, ds.cold_start_items, ks=ks
    )
    pop_lat = _measure_latency_ms(
        lambda u: pop_model.recommend(u, top_k=10, exclude_items=seen_for_test[u]), latency_users
    )
    summary_rows.append({"model": "popularity", **pop_metrics, **pop_lat, "train_seconds": timings["popularity_train_s"]})

    # 2. TruncatedSVD Collaborative Filtering Baseline
    logger.info("Training Baseline 2: TruncatedSVD CF...")
    svd_cfg = cfg["models"]["svd"]
    t0 = time.perf_counter()
    svd_model = SVDRecommender(n_components=int(svd_cfg["n_components"]), random_state=seed).fit(
        ds.train_interaction_matrix
    )
    timings["svd_cf_train_s"] = round(time.perf_counter() - t0, 3)
    svd_recs = svd_model.recommend_all(test_users, top_k=max_k, seen_by_user=seen_for_test)
    svd_metrics = evaluate_recommendations(
        svd_recs, ds.test_user_items, ds.n_items, ds.item_content_vectors, ds.cold_start_items, ks=ks
    )
    svd_lat = _measure_latency_ms(
        lambda u: svd_model.recommend(u, top_k=10, exclude_items=seen_for_test[u]), latency_users
    )
    summary_rows.append({"model": "svd_cf", **svd_metrics, **svd_lat, "train_seconds": timings["svd_cf_train_s"]})

    # 3. Stage 1: PyTorch Two-Tower Neural Retrieval + Vector Index
    logger.info("Training Stage 1: PyTorch Two-Tower Retrieval...")
    tt_cfg = cfg["models"]["two_tower"]
    idx_cfg = cfg["models"]["index"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        # Avoid Windows OpenMP thread-spinning overhead on small MLP batches
        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

    tt_model = TwoTowerModel(
        n_users=ds.n_users,
        n_items=ds.n_items,
        user_feat_dim=ds.user_features.shape[1],
        item_feat_dim=ds.item_features.shape[1],
        embedding_dim=int(tt_cfg["embedding_dim"]),
        hidden_dim=int(tt_cfg["hidden_dim"]),
        dropout=float(tt_cfg["dropout"]),
        temperature=float(tt_cfg["temperature"]),
    )
    history = train_two_tower(
        model=tt_model,
        train_user_idx=ds.train_df["user_idx"].to_numpy(),
        train_item_idx=ds.train_df["item_idx"].to_numpy(),
        user_features=ds.user_features,
        item_features=ds.item_features,
        val_user_items=ds.val_user_items,
        train_user_items=ds.train_user_items,
        batch_size=int(tt_cfg["batch_size"]),
        max_epochs=int(tt_cfg["max_epochs"]),
        learning_rate=float(tt_cfg["learning_rate"]),
        weight_decay=float(tt_cfg["weight_decay"]),
        early_stopping_patience=int(tt_cfg["early_stopping_patience"]),
        eval_k=int(tt_cfg["eval_k"]),
        device=device,
        verbose=True,
    )
    timings["two_tower_train_s"] = round(history.total_train_seconds, 3)

    user_embs, item_embs = tt_model.compute_all_embeddings(ds.user_features, ds.item_features, device=device)
    vec_index = VectorIndex(
        dim=item_embs.shape[1],
        prefer_faiss=bool(idx_cfg.get("prefer_faiss", True)),
        nlist=int(idx_cfg.get("nlist", 32)),
        nprobe=int(idx_cfg.get("nprobe", 8)),
    ).build(item_embs)
    logger.info("Vector index backend: %s (n_items=%d)", vec_index.backend_name, vec_index.n_items)

    rr_cfg = cfg["models"]["reranker"]
    pool_size = int(rr_cfg["candidate_pool_size"])

    tt_recs: dict[int, list[int]] = {}
    tt_cand_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for u in test_users:
        c_items, c_scores = _retrieve_filtered_candidates(
            user_embs, vec_index, u, pool_size=max(pool_size, max_k), exclude_items=seen_for_test[u]
        )
        tt_cand_cache[u] = (c_items, c_scores)
        tt_recs[u] = c_items[:max_k].tolist()

    tt_metrics = evaluate_recommendations(
        tt_recs, ds.test_user_items, ds.n_items, ds.item_content_vectors, ds.cold_start_items, ks=ks
    )
    tt_lat = _measure_latency_ms(
        lambda u: _retrieve_filtered_candidates(user_embs, vec_index, u, pool_size=10, exclude_items=seen_for_test[u]),
        latency_users,
    )
    summary_rows.append({"model": "two_tower_retrieval", **tt_metrics, **tt_lat, "train_seconds": timings["two_tower_train_s"]})

    # 4. Stage 2: Learning-to-Rank Reranker over Stage-1 candidates
    logger.info("Building Stage-2 LTR training slates & fitting reranker...")
    t0 = time.perf_counter()
    X_ltr, y_ltr, groups_ltr = _build_reranker_train_data(
        ds=ds,
        user_embs=user_embs,
        item_embs=item_embs,
        index=vec_index,
        candidate_pool_size=pool_size,
        neg_per_pos=int(rr_cfg["val_neg_per_pos"]),
        max_train_users=int(rr_cfg["max_train_users"]),
        seed=seed,
    )
    reranker = LTRReranker(
        prefer_lightgbm=bool(rr_cfg.get("prefer_lightgbm", True)),
        n_estimators=int(rr_cfg["n_estimators"]),
        learning_rate=float(rr_cfg["learning_rate"]),
        max_depth=int(rr_cfg["max_depth"]),
        num_leaves=int(rr_cfg["num_leaves"]),
        random_state=seed,
    ).fit(X_ltr, y_ltr, groups=groups_ltr)
    timings["reranker_train_s"] = round(time.perf_counter() - t0, 3)
    logger.info(
        "LTR Reranker backend: %s | train_rows=%d | positives=%d",
        reranker.backend_name,
        X_ltr.shape[0],
        int(y_ltr.sum()),
    )

    ltr_recs: dict[int, list[int]] = {}
    for u in test_users:
        c_items, c_scores = tt_cand_cache[u]
        feats = build_candidate_features(
            user_idx=u,
            candidate_items=c_items[:pool_size],
            candidate_scores=c_scores[:pool_size],
            user_content_profile=ds.user_content_profile,
            item_content_vectors=ds.item_content_vectors,
            train_item_counts=ds.train_item_counts,
            train_user_counts=ds.train_user_counts,
            item_mean_rating=ds.item_mean_rating_train,
            user_mean_rating=ds.user_mean_rating_train,
            item_recency_norm=ds.item_recency_norm,
            item_release_year=ds.item_release_year,
            cold_start_max_count=ds.cold_start_max_train_count,
        )
        ranked_items, _ = reranker.rerank(c_items[:pool_size], feats, top_k=max_k)
        ltr_recs[u] = ranked_items

    ltr_metrics = evaluate_recommendations(
        ltr_recs, ds.test_user_items, ds.n_items, ds.item_content_vectors, ds.cold_start_items, ks=ks
    )

    def _serve_two_stage(u: int) -> tuple[list[int], list[float]]:
        c_items, c_scores = _retrieve_filtered_candidates(
            user_embs, vec_index, u, pool_size=pool_size, exclude_items=seen_for_test[u]
        )
        feats = build_candidate_features(
            user_idx=u,
            candidate_items=c_items,
            candidate_scores=c_scores,
            user_content_profile=ds.user_content_profile,
            item_content_vectors=ds.item_content_vectors,
            train_item_counts=ds.train_item_counts,
            train_user_counts=ds.train_user_counts,
            item_mean_rating=ds.item_mean_rating_train,
            user_mean_rating=ds.user_mean_rating_train,
            item_recency_norm=ds.item_recency_norm,
            item_release_year=ds.item_release_year,
            cold_start_max_count=ds.cold_start_max_train_count,
        )
        return reranker.rerank(c_items, feats, top_k=10)

    ltr_lat = _measure_latency_ms(_serve_two_stage, latency_users)
    summary_rows.append({
        "model": "two_tower_plus_ltr",
        **ltr_metrics,
        **ltr_lat,
        "train_seconds": round(timings["two_tower_train_s"] + timings["reranker_train_s"], 3),
    })

    df_summary = pd.DataFrame(summary_rows)
    csv_path = results_dir / "benchmark_summary.csv"
    df_summary.to_csv(csv_path, index=False)

    payload: dict[str, Any] = {
        "dataset_name": ds.dataset_name,
        "is_fallback": ds.is_fallback,
        "seed": seed,
        "device": device,
        "backends": {
            "vector_index": vec_index.backend_name,
            "reranker": reranker.backend_name,
        },
        "dataset_metadata": {
            "n_users": ds.n_users,
            "n_items": ds.n_items,
            **ds.metadata,
        },
        "training_history": history.to_dict(),
        "timings_seconds": timings,
        "ltr_train_stats": {
            "n_rows": int(X_ltr.shape[0]),
            "n_positives": int(y_ltr.sum()),
            "n_groups": len(groups_ltr),
            "candidate_pool_size": pool_size,
        },
        "metrics": summary_rows,
    }
    json_path = results_dir / "benchmark_results.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Save serving bundle for FastAPI
    bundle = {
        "dataset_name": ds.dataset_name,
        "n_users": ds.n_users,
        "n_items": ds.n_items,
        "user_embs": user_embs,
        "item_embs": item_embs,
        "user_id_map": ds.user_id_map,
        "item_id_map": ds.item_id_map,
        "inv_item_id_map": {v: k for k, v in ds.item_id_map.items()},
        "item_titles": ds.item_titles,
        "genre_names": ds.genre_names,
        "user_content_profile": ds.user_content_profile,
        "item_content_vectors": ds.item_content_vectors,
        "train_item_counts": ds.train_item_counts,
        "train_user_counts": ds.train_user_counts,
        "item_mean_rating_train": ds.item_mean_rating_train,
        "user_mean_rating_train": ds.user_mean_rating_train,
        "item_recency_norm": ds.item_recency_norm,
        "item_release_year": ds.item_release_year,
        "cold_start_max_train_count": ds.cold_start_max_train_count,
        "train_user_items": ds.train_user_items,
        "reranker": reranker,
        "candidate_pool_size": pool_size,
        "index_backend": vec_index.backend_name,
        "index_nlist": int(idx_cfg.get("nlist", 32)),
        "index_nprobe": int(idx_cfg.get("nprobe", 8)),
        "prefer_faiss": bool(idx_cfg.get("prefer_faiss", True)),
    }
    joblib.dump(bundle, artifacts_dir / "serving_bundle.joblib")

    # Generate charts
    _plot_training_curves(history.to_dict(), charts_dir / "training_curves.png")
    _plot_model_comparison(df_summary, ds.dataset_name, charts_dir / "model_comparison.png")
    _plot_diversity_coverage_tradeoff(df_summary, ds.dataset_name, charts_dir / "diversity_coverage_tradeoff.png")

    logger.info("Saved benchmark JSON -> %s", json_path)
    logger.info("Saved benchmark CSV  -> %s", csv_path)
    logger.info("Saved charts         -> %s", charts_dir)
    logger.info("Saved serving bundle -> %s", artifacts_dir / "serving_bundle.joblib")

    # Print readable table
    cols = [
        "model", "recall@10", "recall@20", "ndcg@10", "hit_rate@10",
        "mrr@10", "catalog_coverage@10", "ild@10", "cold_start_recall@20",
        "latency_p50_ms", "latency_p95_ms",
    ]
    print("\n=== BENCHMARK SUMMARY ===")
    print(df_summary[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return payload


if __name__ == "__main__":
    run_benchmark()
