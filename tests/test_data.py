"""Tests for dataset generation, chronological splitting, and leakage prevention."""

import numpy as np
import pandas as pd

from recsys.data import (
    _generate_synthetic_ecommerce,
    build_dataset,
    chronological_leave_last_k_split,
)


def test_chronological_split_has_zero_future_leakage() -> None:
    rows = []
    for u in range(5):
        for t in range(1, 11):
            rows.append({
                "user_idx": u,
                "item_idx": t + u * 10,
                "rating": 4,
                "timestamp": 1000 + t * 10,
            })
    df = pd.DataFrame(rows)
    train_df, val_df, test_df = chronological_leave_last_k_split(
        df, val_k=1, test_k=2, min_user_interactions=5
    )

    assert len(train_df) == 5 * 7
    assert len(val_df) == 5 * 1
    assert len(test_df) == 5 * 2

    for u in range(5):
        t_max_train = train_df[train_df["user_idx"] == u]["timestamp"].max()
        t_val = val_df[val_df["user_idx"] == u]["timestamp"]
        t_min_test = test_df[test_df["user_idx"] == u]["timestamp"].min()
        assert t_max_train < t_val.min()
        assert t_val.max() < t_min_test

        # No item overlap across splits for the same user
        i_tr = set(train_df[train_df["user_idx"] == u]["item_idx"])
        i_va = set(val_df[val_df["user_idx"] == u]["item_idx"])
        i_te = set(test_df[test_df["user_idx"] == u]["item_idx"])
        assert i_tr.isdisjoint(i_va)
        assert i_tr.isdisjoint(i_te)
        assert i_va.isdisjoint(i_te)


def test_synthetic_ecommerce_fallback_generator() -> None:
    inter, users, items, cats = _generate_synthetic_ecommerce(
        n_users=60, n_items=90, n_interactions=1500, n_categories=8, seed=7
    )
    assert len(users) == 60
    assert len(items) == 90
    assert len(cats) == 8
    assert {"raw_user_id", "raw_item_id", "rating", "timestamp"}.issubset(inter.columns)
    assert inter["rating"].between(1, 5).all()
    assert not items[cats].isna().any().any()


def test_build_dataset_with_synthetic_config() -> None:
    cfg = {
        "seed": 123,
        "dataset": {
            "prefer_movielens": False,
            "data_dir": "data/raw",
            "min_user_interactions": 5,
            "val_k": 1,
            "test_k": 2,
            "cold_start_max_train_item_count": 5,
            "positive_rating_threshold": 3,
            "synthetic_fallback": {
                "n_users": 80,
                "n_items": 120,
                "n_interactions": 2800,
                "n_categories": 10,
                "cold_start_item_fraction": 0.15,
            },
        },
    }
    ds = build_dataset(cfg)
    assert ds.is_fallback is True
    assert ds.user_features.shape[0] == ds.n_users
    assert ds.item_features.shape[0] == ds.n_items
    assert not np.isnan(ds.user_features).any()
    assert not np.isnan(ds.item_features).any()
    assert ds.train_item_counts.sum() == len(ds.train_df)
    assert len(ds.cold_start_items) > 0
    # Verify train/val/test timestamps per user are strictly ordered
    for u in list(ds.test_user_items.keys())[:20]:
        tr_max = ds.train_df[ds.train_df["user_idx"] == u]["timestamp"].max()
        va_min = ds.val_df[ds.val_df["user_idx"] == u]["timestamp"].min()
        te_min = ds.test_df[ds.test_df["user_idx"] == u]["timestamp"].min()
        assert tr_max <= va_min <= te_min
