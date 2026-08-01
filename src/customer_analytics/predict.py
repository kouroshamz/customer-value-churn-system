"""Batch inference for a new customer snapshot."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from customer_analytics.feature_engineering import build_customer_snapshot


def score_snapshot(
    transactions: pd.DataFrame,
    model_path: str | Path,
    cutoff: str | pd.Timestamp,
    feature_options: dict[str, object],
) -> pd.DataFrame:
    """Create pre-cutoff features and return risk/value predictions."""
    bundle = joblib.load(model_path)
    snapshot = build_customer_snapshot(transactions, cutoff=cutoff, **feature_options)
    features = bundle["features"]
    result = snapshot[["customer_id", "snapshot_date", "historical_clv"]].copy()
    result["churn_probability"] = bundle["churn_model"].predict_proba(snapshot[features])[:, 1]
    result["predicted_value_90d"] = np.expm1(
        bundle["value_model"].predict(snapshot[features])
    ).clip(min=0)
    result["retention_candidate"] = result["churn_probability"].ge(bundle["threshold"])
    return result.sort_values("churn_probability", ascending=False)
