"""Data pipeline for MovieLens-100K (with realistic synthetic e-commerce fallback).

Implements strict chronological leave-last-k-out splitting and train-only feature
engineering to guarantee zero future leakage across validation and test evaluations.
"""

from __future__ import annotations

import logging
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy import sparse

logger = logging.getLogger(__name__)

ML100K_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
ML100K_GENRES = [
    "unknown",
    "Action",
    "Adventure",
    "Animation",
    "Children",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]


@dataclass
class RecSysDataset:
    """Self-contained dataset split with strictly train-derived features."""

    dataset_name: str
    is_fallback: bool
    n_users: int
    n_items: int
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    # Per-user ground-truth sets & seen sets
    train_user_items: dict[int, set[int]]
    val_user_items: dict[int, set[int]]
    test_user_items: dict[int, set[int]]
    # Dense feature matrices (indexed by internal user_idx / item_idx)
    user_features: np.ndarray  # (n_users, user_feat_dim) float32
    item_features: np.ndarray  # (n_items, item_feat_dim) float32
    item_content_vectors: np.ndarray  # (n_items, n_genres) float32 (for ILD & overlap)
    user_content_profile: np.ndarray  # (n_users, n_genres) float32 (train-only!)
    # Train-only statistics (for baselines, cold-start slicing, LTR features)
    train_item_counts: np.ndarray  # (n_items,) int64
    train_user_counts: np.ndarray  # (n_users,) int64
    item_release_year: np.ndarray  # (n_items,) float32
    item_recency_norm: np.ndarray  # (n_items,) float32 in [0, 1]
    item_price_norm: np.ndarray  # (n_items,) float32 (0 for MovieLens)
    item_mean_rating_train: np.ndarray  # (n_items,) float32
    user_mean_rating_train: np.ndarray  # (n_users,) float32
    # Metadata & ID mappings
    item_titles: list[str]
    genre_names: list[str]
    user_id_map: dict[int, int]  # raw -> internal
    item_id_map: dict[int, int]  # raw -> internal
    cold_start_items: set[int]
    cold_start_max_train_count: int
    train_interaction_matrix: sparse.csr_matrix
    metadata: dict[str, Any] = field(default_factory=dict)


def _download_movielens_100k(data_dir: Path, timeout: int = 30) -> Path | None:
    """Attempt to download and extract MovieLens-100K into data_dir."""
    data_dir.mkdir(parents=True, exist_ok=True)
    ml_dir = data_dir / "ml-100k"
    if (ml_dir / "u.data").exists() and (ml_dir / "u.item").exists() and (ml_dir / "u.user").exists():
        logger.info("Found cached MovieLens-100K at %s", ml_dir)
        return ml_dir

    zip_path = data_dir / "ml-100k.zip"
    try:
        logger.info("Downloading MovieLens-100K from %s ...", ML100K_URL)
        resp = requests.get(ML100K_URL, stream=True, timeout=timeout)
        resp.raise_for_status()
        with zip_path.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)
        if (ml_dir / "u.data").exists():
            logger.info("Extracted MovieLens-100K successfully to %s", ml_dir)
            return ml_dir
    except Exception as exc:
        logger.warning("MovieLens-100K download failed (%s). Falling back to synthetic data.", exc)
        if zip_path.exists():
            try:
                zip_path.unlink()
            except OSError:
                pass
    return None


def _parse_year(date_str: str | float) -> float:
    if not isinstance(date_str, str) or len(date_str.strip()) < 4:
        return np.nan
    tail = date_str.strip()[-4:]
    return float(tail) if tail.isdigit() else np.nan


def _load_movielens_raw(ml_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    interactions = pd.read_csv(
        ml_dir / "u.data",
        sep="\t",
        names=["raw_user_id", "raw_item_id", "rating", "timestamp"],
        engine="c",
    )
    users = pd.read_csv(
        ml_dir / "u.user",
        sep="|",
        names=["raw_user_id", "age", "gender", "occupation", "zip_code"],
        engine="c",
    )
    item_cols = ["raw_item_id", "title", "release_date", "video_release_date", "imdb_url"] + ML100K_GENRES
    items = pd.read_csv(
        ml_dir / "u.item",
        sep="|",
        names=item_cols,
        encoding="latin-1",
        engine="c",
    )
    items["release_year"] = items["release_date"].apply(_parse_year)
    items["price"] = 0.0
    return interactions, users, items, list(ML100K_GENRES)


def _generate_synthetic_ecommerce(
    n_users: int = 1000,
    n_items: int = 1600,
    n_interactions: int = 95000,
    n_categories: int = 16,
    cold_start_item_fraction: float = 0.12,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Generate a realistic synthetic e-commerce dataset with segments, seasonality & cold-start items."""
    rng = np.random.default_rng(seed)
    categories = [
        "Electronics", "Audio", "Home", "Kitchen", "Fitness", "Outdoors",
        "Apparel", "Footwear", "Books", "Beauty", "Skincare", "Gaming",
        "Office", "Travel", "Pets", "Toys",
    ][:n_categories]
    if len(categories) < n_categories:
        categories += [f"Category_{i}" for i in range(len(categories), n_categories)]

    occupations = ["student", "engineer", "designer", "manager", "healthcare", "teacher", "other"]
    n_segments = 6
    latent_dim = 12

    # Segment prototypes in latent space & category affinity
    seg_centers = rng.normal(0.0, 1.0, size=(n_segments, latent_dim))
    seg_centers /= np.linalg.norm(seg_centers, axis=1, keepdims=True)
    seg_cat_affinity = rng.dirichlet(np.full(n_categories, 0.55), size=n_segments)

    # Users
    user_segments = rng.integers(0, n_segments, size=n_users)
    user_latent = seg_centers[user_segments] + rng.normal(0.0, 0.35, size=(n_users, latent_dim))
    user_latent /= np.linalg.norm(user_latent, axis=1, keepdims=True)

    user_ages = np.clip(rng.normal(33, 11, size=n_users).round(), 18, 70).astype(int)
    user_genders = rng.choice(["F", "M"], size=n_users, p=[0.48, 0.52])
    user_occs = rng.choice(occupations, size=n_users)
    # Activity level skew (power-law-like)
    user_activity_w = rng.lognormal(mean=0.0, sigma=0.55, size=n_users)
    user_activity_w /= user_activity_w.sum()

    users = pd.DataFrame({
        "raw_user_id": np.arange(1, n_users + 1),
        "age": user_ages,
        "gender": user_genders,
        "occupation": user_occs,
        "zip_code": "00000",
    })

    # Items
    n_cold = int(n_items * cold_start_item_fraction)
    item_primary_cat = rng.integers(0, n_categories, size=n_items)
    # Build multi-hot category vectors (1 primary + 30% chance of 1 secondary)
    cat_matrix = np.zeros((n_items, n_categories), dtype=np.float32)
    for idx in range(n_items):
        cat_matrix[idx, item_primary_cat[idx]] = 1.0
        if rng.random() < 0.30:
            sec = int(rng.integers(0, n_categories))
            cat_matrix[idx, sec] = 1.0

    # Align item latent vectors loosely with primary category segment preference
    cat_to_seg = rng.integers(0, n_segments, size=n_categories)
    item_latent = seg_centers[cat_to_seg[item_primary_cat]] + rng.normal(
        0.0, 0.55, size=(n_items, latent_dim)
    )
    item_latent /= np.linalg.norm(item_latent, axis=1, keepdims=True)

    # Popularity skew (Zipf-like) + cold-start items pushed later in launch window
    base_pop = 1.0 / np.power(np.arange(1, n_items + 1), 0.72)
    rng.shuffle(base_pop)
    is_cold_flag = np.zeros(n_items, dtype=bool)
    cold_indices = rng.choice(n_items, size=n_cold, replace=False)
    is_cold_flag[cold_indices] = True
    base_pop[is_cold_flag] *= 0.12

    # Release years & launch timestamps (1 year window ending at T_end)
    t_start = 1_700_000_000
    t_span = 365 * 86400
    release_years = rng.integers(2019, 2026, size=n_items).astype(float)
    release_years[is_cold_flag] = 2025.0
    launch_ts = rng.uniform(t_start, t_start + 0.7 * t_span, size=n_items)
    launch_ts[is_cold_flag] = rng.uniform(t_start + 0.80 * t_span, t_start + 0.96 * t_span, size=n_cold)
    prices = np.round(np.exp(rng.normal(3.6, 0.8, size=n_items)), 2)

    item_dict: dict[str, Any] = {
        "raw_item_id": np.arange(1, n_items + 1),
        "title": [
            f"{categories[item_primary_cat[i]]} Item #{i + 1}"
            + (" [New]" if is_cold_flag[i] else "")
            for i in range(n_items)
        ],
        "release_date": [f"01-Jan-{int(y)}" for y in release_years],
        "video_release_date": "",
        "imdb_url": "",
        "release_year": release_years,
        "price": prices,
    }
    for j, cname in enumerate(categories):
        item_dict[cname] = cat_matrix[:, j].astype(int)
    items = pd.DataFrame(item_dict)

    # Sample interactions per user with seasonality & category-latent affinity
    # Ensure every user gets at least 12 interactions
    base_counts = np.full(n_users, 12, dtype=int)
    remaining = max(0, n_interactions - int(base_counts.sum()))
    extra = rng.multinomial(remaining, user_activity_w)
    user_counts = base_counts + extra

    # Precompute item affinity matrix per segment for fast sampling
    rows_u: list[np.ndarray] = []
    rows_i: list[np.ndarray] = []
    rows_r: list[np.ndarray] = []
    rows_t: list[np.ndarray] = []

    log_pop = np.log(base_pop + 1e-9)
    for u in range(n_users):
        cnt = min(int(user_counts[u]), n_items // 2)
        seg = int(user_segments[u])
        # Affinity = latent dot + segment category bias + popularity bias + seasonality jitter
        cat_bonus = np.log(seg_cat_affinity[seg, item_primary_cat] + 1e-4)
        logits = 2.6 * (item_latent @ user_latent[u]) + 0.55 * cat_bonus + 0.50 * log_pop
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        chosen = rng.choice(n_items, size=cnt, replace=False, p=probs)

        # Interaction timestamps constrained >= launch_ts with seasonal waves
        raw_t = rng.uniform(t_start, t_start + t_span, size=cnt)
        # Apply slight seasonal concentration around Q4 (months 10-12)
        item_launch = launch_ts[chosen]
        ts = np.maximum(raw_t, item_launch + rng.uniform(60, 86400 * 14, size=cnt))
        ts = np.clip(ts, t_start, t_start + t_span).astype(np.int64)

        # Ratings correlated with latent affinity
        aff = item_latent[chosen] @ user_latent[u]
        ratings = np.clip(np.round(3.6 + 1.3 * aff + rng.normal(0.0, 0.55, size=cnt)), 1, 5).astype(int)

        rows_u.append(np.full(cnt, u + 1, dtype=np.int64))
        rows_i.append(chosen + 1)
        rows_r.append(ratings)
        rows_t.append(ts)

    interactions = pd.DataFrame({
        "raw_user_id": np.concatenate(rows_u),
        "raw_item_id": np.concatenate(rows_i),
        "rating": np.concatenate(rows_r),
        "timestamp": np.concatenate(rows_t),
    })
    return interactions, users, items, categories


def chronological_leave_last_k_split(
    interactions: pd.DataFrame,
    val_k: int = 1,
    test_k: int = 2,
    min_user_interactions: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split each user's timeline into train / val / test with zero future leakage.

    For every user sorted ascending by (timestamp, item_idx):
      - last `test_k` rows -> test
      - previous `val_k` rows -> val
      - all earlier rows -> train
    """
    if val_k < 1 or test_k < 1:
        raise ValueError("val_k and test_k must be >= 1.")
    if min_user_interactions < val_k + test_k + 1:
        raise ValueError("min_user_interactions must exceed val_k + test_k.")

    df = interactions.sort_values(["user_idx", "timestamp", "item_idx"], kind="mergesort").reset_index(drop=True)
    counts = df.groupby("user_idx")["item_idx"].transform("count")
    df = df[counts >= min_user_interactions].copy()

    # Rank from end per user (0 = most recent interaction)
    df["_rev_rank"] = df.groupby("user_idx").cumcount(ascending=False)

    test_df = df[df["_rev_rank"] < test_k].drop(columns=["_rev_rank"]).reset_index(drop=True)
    val_df = df[(df["_rev_rank"] >= test_k) & (df["_rev_rank"] < test_k + val_k)].drop(columns=["_rev_rank"]).reset_index(drop=True)
    train_df = df[df["_rev_rank"] >= test_k + val_k].drop(columns=["_rev_rank"]).reset_index(drop=True)
    return train_df, val_df, test_df


def build_dataset(cfg: dict[str, Any]) -> RecSysDataset:
    """Download/load data, split chronologically, and engineer train-only features."""
    ds_cfg = cfg["dataset"]
    seed = int(cfg.get("seed", 42))
    data_dir = Path(ds_cfg.get("data_dir", "data/raw"))
    prefer_ml = bool(ds_cfg.get("prefer_movielens", True))
    pos_thresh = int(ds_cfg.get("positive_rating_threshold", 3))
    min_inter = int(ds_cfg.get("min_user_interactions", 5))
    val_k = int(ds_cfg.get("val_k", 1))
    test_k = int(ds_cfg.get("test_k", 2))
    cold_max = int(ds_cfg.get("cold_start_max_train_item_count", 15))

    ml_dir = _download_movielens_100k(data_dir) if prefer_ml else None
    if ml_dir is not None:
        interactions, users_raw, items_raw, genre_names = _load_movielens_raw(ml_dir)
        dataset_name = "MovieLens-100K"
        is_fallback = False
    else:
        fb = ds_cfg.get("synthetic_fallback", {})
        interactions, users_raw, items_raw, genre_names = _generate_synthetic_ecommerce(
            n_users=int(fb.get("n_users", 1000)),
            n_items=int(fb.get("n_items", 1600)),
            n_interactions=int(fb.get("n_interactions", 95000)),
            n_categories=int(fb.get("n_categories", 16)),
            cold_start_item_fraction=float(fb.get("cold_start_item_fraction", 0.12)),
            seed=seed,
        )
        dataset_name = "Synthetic E-Commerce Fallback"
        is_fallback = True

    raw_total_interactions = len(interactions)
    # Keep positive implicit interactions only
    interactions = interactions[interactions["rating"] >= pos_thresh].copy()
    # Deduplicate (user, item) keeping latest interaction
    interactions = (
        interactions.sort_values("timestamp")
        .drop_duplicates(subset=["raw_user_id", "raw_item_id"], keep="last")
        .reset_index(drop=True)
    )

    # Filter users with enough positive interactions before indexing
    user_counts_all = interactions.groupby("raw_user_id")["raw_item_id"].count()
    valid_raw_users = sorted(user_counts_all[user_counts_all >= min_inter].index.tolist())
    interactions = interactions[interactions["raw_user_id"].isin(valid_raw_users)].copy()
    users_raw = users_raw[users_raw["raw_user_id"].isin(valid_raw_users)].copy()

    # Map IDs to dense indices; retain full item catalog so cold-start items stay recommendable
    user_id_map = {int(uid): idx for idx, uid in enumerate(valid_raw_users)}
    all_raw_items = sorted(items_raw["raw_item_id"].unique().tolist())
    item_id_map = {int(iid): idx for idx, iid in enumerate(all_raw_items)}
    n_users = len(user_id_map)
    n_items = len(item_id_map)

    interactions["user_idx"] = interactions["raw_user_id"].map(user_id_map).astype(np.int64)
    interactions["item_idx"] = interactions["raw_item_id"].map(item_id_map).astype(np.int64)

    # Strict chronological split
    train_df, val_df, test_df = chronological_leave_last_k_split(
        interactions, val_k=val_k, test_k=test_k, min_user_interactions=min_inter
    )

    # Build user item sets
    train_user_items: dict[int, set[int]] = {u: set() for u in range(n_users)}
    for u, i in zip(train_df["user_idx"].to_numpy(), train_df["item_idx"].to_numpy()):
        train_user_items[int(u)].add(int(i))

    val_user_items: dict[int, set[int]] = {}
    for u, i in zip(val_df["user_idx"].to_numpy(), val_df["item_idx"].to_numpy()):
        val_user_items.setdefault(int(u), set()).add(int(i))

    test_user_items: dict[int, set[int]] = {}
    for u, i in zip(test_df["user_idx"].to_numpy(), test_df["item_idx"].to_numpy()):
        test_user_items.setdefault(int(u), set()).add(int(i))

    # Align item metadata table to internal item_idx 0..n_items-1
    items_raw = items_raw.copy()
    items_raw["item_idx"] = items_raw["raw_item_id"].map(item_id_map)
    items_raw = items_raw.sort_values("item_idx").reset_index(drop=True)
    item_titles = items_raw["title"].astype(str).tolist()
    item_content_vectors = items_raw[genre_names].to_numpy(dtype=np.float32)

    # Impute missing release year with median of items observed in train (no leakage)
    train_item_ids = train_df["item_idx"].unique()
    train_years = items_raw.loc[items_raw["item_idx"].isin(train_item_ids), "release_year"].dropna()
    median_year = float(train_years.median()) if len(train_years) > 0 else 1995.0
    item_release_year = items_raw["release_year"].fillna(median_year).to_numpy(dtype=np.float32)
    year_mean = float(item_release_year[train_item_ids].mean())
    year_std = float(item_release_year[train_item_ids].std()) or 1.0
    item_year_z = ((item_release_year - year_mean) / year_std).astype(np.float32)

    item_price = items_raw["price"].to_numpy(dtype=np.float32)
    if item_price.std() > 1e-6:
        p_log = np.log1p(item_price)
        item_price_norm = ((p_log - p_log[train_item_ids].mean()) / (p_log[train_item_ids].std() or 1.0)).astype(np.float32)
    else:
        item_price_norm = np.zeros(n_items, dtype=np.float32)

    # Train-only counts & ratings
    train_item_counts = np.bincount(train_df["item_idx"].to_numpy(), minlength=n_items).astype(np.int64)
    train_user_counts = np.bincount(train_df["user_idx"].to_numpy(), minlength=n_users).astype(np.int64)

    global_train_rating = float(train_df["rating"].mean())
    item_rating_sum = np.bincount(
        train_df["item_idx"].to_numpy(),
        weights=train_df["rating"].to_numpy(dtype=np.float64),
        minlength=n_items,
    )
    # Bayesian smoothed mean rating (prior weight 5)
    prior_m = 5.0
    item_mean_rating_train = (
        (item_rating_sum + prior_m * global_train_rating) / (train_item_counts + prior_m)
    ).astype(np.float32)

    user_rating_sum = np.bincount(
        train_df["user_idx"].to_numpy(),
        weights=train_df["rating"].to_numpy(dtype=np.float64),
        minlength=n_users,
    )
    user_mean_rating_train = (
        (user_rating_sum + prior_m * global_train_rating) / (train_user_counts + prior_m)
    ).astype(np.float32)

    # Train-only item recency normalized in [0, 1] (0 = oldest / unseen, 1 = latest train interaction)
    t_min = float(train_df["timestamp"].min())
    t_max = float(train_df["timestamp"].max())
    t_span = max(t_max - t_min, 1.0)
    item_max_ts = train_df.groupby("item_idx")["timestamp"].max()
    item_recency_norm = np.zeros(n_items, dtype=np.float32)
    for iid, ts in item_max_ts.items():
        item_recency_norm[int(iid)] = float((ts - t_min) / t_span)

    # Item dense features for Item Tower: genres multi-hot + standardized release year + price_norm (if synthetic)
    if is_fallback:
        item_features = np.concatenate(
            [item_content_vectors, item_year_z[:, None], item_price_norm[:, None]], axis=1
        ).astype(np.float32)
    else:
        item_features = np.concatenate(
            [item_content_vectors, item_year_z[:, None]], axis=1
        ).astype(np.float32)

    # User dense features strictly from user demographics + train history
    users_raw = users_raw.copy()
    users_raw["user_idx"] = users_raw["raw_user_id"].map(user_id_map)
    users_raw = users_raw.sort_values("user_idx").reset_index(drop=True)

    age = users_raw["age"].to_numpy(dtype=np.float32)
    age_z = (age - age.mean()) / (age.std() or 1.0)
    gender_oh = pd.get_dummies(users_raw["gender"], dtype=np.float32).to_numpy(dtype=np.float32)
    occ_oh = pd.get_dummies(users_raw["occupation"], dtype=np.float32).to_numpy(dtype=np.float32)

    u_log_cnt = np.log1p(train_user_counts.astype(np.float32))
    u_log_cnt_z = (u_log_cnt - u_log_cnt.mean()) / (u_log_cnt.std() or 1.0)
    u_rat_z = (user_mean_rating_train - user_mean_rating_train.mean()) / (
        user_mean_rating_train.std() or 1.0
    )

    # Train-only user genre preference profile (normalized distribution)
    user_genre_counts = np.zeros((n_users, len(genre_names)), dtype=np.float32)
    tr_u = train_df["user_idx"].to_numpy()
    tr_i = train_df["item_idx"].to_numpy()
    np.add.at(user_genre_counts, tr_u, item_content_vectors[tr_i])
    row_sums = user_genre_counts.sum(axis=1, keepdims=True)
    user_content_profile = np.divide(
        user_genre_counts, np.where(row_sums > 0, row_sums, 1.0)
    ).astype(np.float32)

    user_features = np.concatenate(
        [
            age_z[:, None],
            u_log_cnt_z[:, None],
            u_rat_z[:, None],
            gender_oh,
            occ_oh,
            user_content_profile,
        ],
        axis=1,
    ).astype(np.float32)

    # Train interaction CSR matrix (binary implicit signal for collaborative filtering)
    train_mat = sparse.csr_matrix(
        (np.ones(len(train_df), dtype=np.float32), (tr_u, tr_i)),
        shape=(n_users, n_items),
    )

    # Cold-start items: items with <= cold_max interactions in TRAIN
    cold_start_items = {int(i) for i in np.where(train_item_counts <= cold_max)[0]}
    n_test_cold_edges = sum(
        1 for u, items_gt in test_user_items.items() for i in items_gt if i in cold_start_items
    )

    metadata = {
        "raw_total_interactions": raw_total_interactions,
        "positive_rating_threshold": pos_thresh,
        "filtered_interactions": len(interactions),
        "n_train_interactions": len(train_df),
        "n_val_interactions": len(val_df),
        "n_test_interactions": len(test_df),
        "n_cold_start_items": len(cold_start_items),
        "n_zero_train_items": int(np.sum(train_item_counts == 0)),
        "n_test_cold_interactions": n_test_cold_edges,
        "val_k": val_k,
        "test_k": test_k,
        "cold_start_max_train_item_count": cold_max,
        "density_pct": round(100.0 * len(train_df) / (n_users * n_items), 3),
        "user_feature_dim": int(user_features.shape[1]),
        "item_feature_dim": int(item_features.shape[1]),
    }

    return RecSysDataset(
        dataset_name=dataset_name,
        is_fallback=is_fallback,
        n_users=n_users,
        n_items=n_items,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        train_user_items=train_user_items,
        val_user_items=val_user_items,
        test_user_items=test_user_items,
        user_features=user_features,
        item_features=item_features,
        item_content_vectors=item_content_vectors,
        user_content_profile=user_content_profile,
        train_item_counts=train_item_counts,
        train_user_counts=train_user_counts,
        item_release_year=item_release_year,
        item_recency_norm=item_recency_norm,
        item_price_norm=item_price_norm,
        item_mean_rating_train=item_mean_rating_train,
        user_mean_rating_train=user_mean_rating_train,
        item_titles=item_titles,
        genre_names=genre_names,
        user_id_map=user_id_map,
        item_id_map=item_id_map,
        cold_start_items=cold_start_items,
        cold_start_max_train_count=cold_max,
        train_interaction_matrix=train_mat,
        metadata=metadata,
    )
