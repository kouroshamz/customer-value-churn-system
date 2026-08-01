from __future__ import annotations

import pandas as pd

from customer_analytics.feature_engineering import (
    assert_temporal_integrity,
    attach_targets,
    build_customer_snapshot,
    build_snapshot_dataset,
    model_feature_columns,
)


def test_snapshot_ignores_events_at_and_after_cutoff(transactions: pd.DataFrame) -> None:
    cutoff = pd.Timestamp("2011-06-01")
    snapshot = build_customer_snapshot(transactions, cutoff, minimum_history_days=30)
    changed = transactions.copy()
    future = changed["invoice_date"].ge(cutoff)
    changed.loc[future, "revenue"] = changed.loc[future, "revenue"] * 1_000_000
    changed.loc[future, "unit_price"] = changed.loc[future, "unit_price"] * 1_000_000
    changed_snapshot = build_customer_snapshot(changed, cutoff, minimum_history_days=30)
    columns = [column for column in model_feature_columns(snapshot) if column != "country"]
    pd.testing.assert_frame_equal(
        snapshot.sort_values("customer_id")[columns].reset_index(drop=True),
        changed_snapshot.sort_values("customer_id")[columns].reset_index(drop=True),
    )


def test_targets_use_future_window(transactions: pd.DataFrame) -> None:
    cutoff = pd.Timestamp("2011-06-01")
    snapshot = build_customer_snapshot(transactions, cutoff, minimum_history_days=30)
    labelled = attach_targets(snapshot, transactions, cutoff)
    assert set(labelled["churn_60d"].unique()).issubset({0, 1})
    assert (labelled["purchased_60d"] + labelled["churn_60d"] == 1).all()
    assert (labelled["future_value_90d"] >= 0).all()


def test_configured_splits_are_strictly_temporal(transactions: pd.DataFrame) -> None:
    prediction = {
        "observation_days": 365,
        "minimum_history_days": 30,
        "purchase_horizon_days": 60,
        "value_horizon_days": 90,
        "train_cutoffs": ["2010-06-01", "2010-09-01", "2010-12-01"],
        "validation_cutoffs": ["2011-03-01"],
        "test_cutoffs": ["2011-06-01"],
    }
    features = {"rolling_windows": [30, 90], "decay_half_life_days": 60, "inactivity_days": 90}
    dataset = build_snapshot_dataset(transactions, prediction, features)
    assert_temporal_integrity(dataset)
