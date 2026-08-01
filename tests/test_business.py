from __future__ import annotations

import pandas as pd

from customer_analytics.business import build_retention_policy
from customer_analytics.experiment import two_proportion_sample_size


def test_retention_policy_respects_contact_cap() -> None:
    scores = pd.DataFrame(
        {
            "customer_id": [str(value) for value in range(10)],
            "snapshot_date": pd.Timestamp("2011-09-01"),
            "churn_probability": [0.9] * 10,
            "predicted_value_90d": [1000.0] * 10,
            "historical_clv": [5000.0] * 10,
        }
    )
    segments = scores[["customer_id", "snapshot_date"]].assign(persona="At-risk VIPs")
    config = {
        "margin_rate": 0.35,
        "save_rate": 0.12,
        "contact_cost": 1.5,
        "offer_cost": 8.0,
        "max_contact_rate": 0.2,
        "value_cap_quantile": 0.99,
    }
    policy = build_retention_policy(scores, segments, config, threshold=0.5)
    assert policy["contact"].sum() == 2


def test_sample_size_increases_for_smaller_effect() -> None:
    assert two_proportion_sample_size(0.30, 0.02) > two_proportion_sample_size(0.30, 0.05)
