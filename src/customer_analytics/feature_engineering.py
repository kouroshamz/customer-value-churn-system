"""Leakage-safe customer snapshot and target construction."""

from __future__ import annotations

import logging
from collections.abc import Iterable

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

IDENTIFIER_COLUMNS = ["customer_id", "snapshot_date", "split"]
TARGET_COLUMNS = ["purchased_60d", "churn_60d", "future_value_90d"]

FEATURE_CATALOG: dict[str, str] = {
    "recency_days": "Days since the most recent purchase at the snapshot.",
    "frequency_orders": "Distinct invoices in the observation window.",
    "monetary_value": "Revenue in the observation window.",
    "tenure_days": "Days between first purchase and snapshot.",
    "average_order_value": "Observation-window revenue per invoice.",
    "mean_purchase_interval_days": "Mean days between distinct purchase dates.",
    "std_purchase_interval_days": "Volatility of days between purchases.",
    "purchase_velocity_30d": "Invoices per 30 days in the latest 30-day window.",
    "purchase_trend": "Recent 30-day order count versus the prior 30 days.",
    "spend_trend": "Recent 30-day spend versus the prior 30 days.",
    "category_diversity": "Distinct description-prefix category proxies.",
    "product_diversity": "Distinct product stock codes.",
    "unique_skus": "Distinct product stock codes (explicit business alias).",
    "weekend_purchase_ratio": "Share of purchase lines recorded on weekends.",
    "seasonality_month_sin": "Cyclic calendar month of the scoring snapshot (sine).",
    "seasonality_month_cos": "Cyclic calendar month of the scoring snapshot (cosine).",
    "discount_behavior": "Mean relative discount versus the SKU median price.",
    "customer_age_days": "Customer tenure at snapshot (business alias).",
    "inactivity_days": "Days since latest purchase (business alias).",
    "growth_rate": "Recent 90-day spend growth versus preceding 90 days.",
    "previous_churn_flag": "Whether inactivity already exceeds the configured threshold.",
    "historical_clv": "Annualised historical revenue run rate.",
    "decay_weighted_spend": "Spend exponentially weighted toward recent activity.",
    "decay_weighted_frequency": "Invoice activity exponentially weighted toward recency.",
    "behavioral_volatility": "Coefficient of variation of monthly spend.",
    "country": "Most common customer country before the snapshot.",
}


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide with finite output and a zero-safe denominator."""
    result = numerator / denominator.replace(0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan).fillna(0)


def _mode(series: pd.Series) -> str:
    modes = series.mode()
    return str(modes.iloc[0]) if not modes.empty else "Unknown"


def build_customer_snapshot(
    transactions: pd.DataFrame,
    cutoff: str | pd.Timestamp,
    observation_days: int = 365,
    minimum_history_days: int = 90,
    rolling_windows: Iterable[int] = (30, 60, 90, 180),
    decay_half_life_days: int = 60,
    inactivity_days: int = 90,
) -> pd.DataFrame:
    """Create features using only events strictly before one cutoff.

    A customer becomes eligible only after ``minimum_history_days`` have passed
    since their first observed purchase. This prevents brand-new customers from
    being treated as if their truncated history were complete.
    """
    snapshot_date = pd.Timestamp(cutoff)
    prior = transactions.loc[transactions["invoice_date"] < snapshot_date].copy()
    if prior.empty:
        return pd.DataFrame()

    first_ever = prior.groupby("customer_id")["invoice_date"].min()
    eligible = first_ever.index[(snapshot_date - first_ever).dt.days >= minimum_history_days]
    history_start = snapshot_date - pd.Timedelta(days=observation_days)
    history = prior.loc[
        prior["customer_id"].isin(eligible) & prior["invoice_date"].ge(history_start)
    ].copy()
    if history.empty:
        return pd.DataFrame()

    # The public data has no promotion flag or list price. The relative-price
    # proxy must use this snapshot's historical SKU medians; a full-data median
    # would leak future price changes into earlier snapshots.
    historical_sku_median = history.groupby("stock_code")["unit_price"].transform("median")
    history["discount_proxy"] = (
        (1 - history["unit_price"] / historical_sku_median).clip(0, 1).fillna(0)
    )

    group = history.groupby("customer_id", observed=True)
    base = group.agg(
        last_purchase=("invoice_date", "max"),
        frequency_orders=("invoice_id", "nunique"),
        monetary_value=("revenue", "sum"),
        total_items=("quantity", "sum"),
        product_diversity=("stock_code", "nunique"),
        category_diversity=("category_proxy", "nunique"),
        weekend_purchase_ratio=("invoice_date", lambda values: values.dt.dayofweek.ge(5).mean()),
        discount_behavior=("discount_proxy", "mean"),
        country=("country", _mode),
    )
    base["recency_days"] = (snapshot_date - base.pop("last_purchase")).dt.total_seconds() / 86400
    base["tenure_days"] = (
        snapshot_date - first_ever.reindex(base.index)
    ).dt.total_seconds() / 86400
    base["average_order_value"] = _safe_ratio(base["monetary_value"], base["frequency_orders"])
    base["unique_skus"] = base["product_diversity"]
    base["customer_age_days"] = base["tenure_days"]
    base["inactivity_days"] = base["recency_days"]
    base["previous_churn_flag"] = base["recency_days"].ge(inactivity_days).astype(int)
    observed_days = base["tenure_days"].clip(lower=30, upper=observation_days)
    base["historical_clv"] = base["monetary_value"] * 365.25 / observed_days

    order_days = (
        history[["customer_id", "invoice_id", "invoice_date"]]
        .drop_duplicates(["customer_id", "invoice_id"])
        .sort_values(["customer_id", "invoice_date"])
    )
    intervals = order_days.groupby("customer_id")["invoice_date"].diff().dt.total_seconds() / 86400
    interval_frame = order_days[["customer_id"]].assign(interval_days=intervals)
    base["mean_purchase_interval_days"] = interval_frame.groupby("customer_id")[
        "interval_days"
    ].mean()
    base["std_purchase_interval_days"] = interval_frame.groupby("customer_id")[
        "interval_days"
    ].std()

    for window in sorted(set(int(value) for value in rolling_windows)):
        recent = history.loc[history["invoice_date"].ge(snapshot_date - pd.Timedelta(days=window))]
        recent_group = recent.groupby("customer_id", observed=True)
        base[f"orders_{window}d"] = (
            recent_group["invoice_id"].nunique().reindex(base.index, fill_value=0)
        )
        base[f"spend_{window}d"] = recent_group["revenue"].sum().reindex(base.index, fill_value=0)

    recent_30 = history.loc[history["invoice_date"].ge(snapshot_date - pd.Timedelta(days=30))]
    previous_30 = history.loc[
        history["invoice_date"].between(
            snapshot_date - pd.Timedelta(days=60),
            snapshot_date - pd.Timedelta(days=30),
            inclusive="left",
        )
    ]
    recent_orders = (
        recent_30.groupby("customer_id")["invoice_id"].nunique().reindex(base.index, fill_value=0)
    )
    previous_orders = (
        previous_30.groupby("customer_id")["invoice_id"].nunique().reindex(base.index, fill_value=0)
    )
    recent_spend = (
        recent_30.groupby("customer_id")["revenue"].sum().reindex(base.index, fill_value=0)
    )
    previous_spend = (
        previous_30.groupby("customer_id")["revenue"].sum().reindex(base.index, fill_value=0)
    )
    base["purchase_velocity_30d"] = recent_orders
    base["purchase_trend"] = _safe_ratio(recent_orders - previous_orders, previous_orders.abs() + 1)
    base["spend_trend"] = _safe_ratio(recent_spend - previous_spend, previous_spend.abs() + 1)

    recent_90 = history.loc[history["invoice_date"].ge(snapshot_date - pd.Timedelta(days=90))]
    previous_90 = history.loc[
        history["invoice_date"].between(
            snapshot_date - pd.Timedelta(days=180),
            snapshot_date - pd.Timedelta(days=90),
            inclusive="left",
        )
    ]
    spend_90 = recent_90.groupby("customer_id")["revenue"].sum().reindex(base.index, fill_value=0)
    spend_previous_90 = (
        previous_90.groupby("customer_id")["revenue"].sum().reindex(base.index, fill_value=0)
    )
    base["growth_rate"] = _safe_ratio(spend_90 - spend_previous_90, spend_previous_90.abs() + 1)

    last_month = (snapshot_date.month - 1) / 12 * 2 * np.pi
    base["seasonality_month_sin"] = np.sin(last_month)
    base["seasonality_month_cos"] = np.cos(last_month)

    age_days = (snapshot_date - history["invoice_date"]).dt.total_seconds() / 86400
    history["decay_weight"] = np.power(0.5, age_days / decay_half_life_days)
    history["weighted_revenue"] = history["revenue"] * history["decay_weight"]
    base["decay_weighted_spend"] = history.groupby("customer_id")["weighted_revenue"].sum()
    weighted_orders = (
        history.drop_duplicates(["customer_id", "invoice_id"])
        .groupby("customer_id")["decay_weight"]
        .sum()
    )
    base["decay_weighted_frequency"] = weighted_orders

    monthly = (
        history.assign(month=history["invoice_date"].dt.to_period("M"))
        .groupby(["customer_id", "month"])["revenue"]
        .sum()
    )
    monthly_stats = monthly.groupby("customer_id").agg(["mean", "std"])
    base["behavioral_volatility"] = _safe_ratio(
        monthly_stats["std"], monthly_stats["mean"]
    ).reindex(base.index)

    base["snapshot_date"] = snapshot_date
    base = base.reset_index()
    numeric = base.select_dtypes(include=["number"]).columns
    base[numeric] = base[numeric].replace([np.inf, -np.inf], np.nan).fillna(0)
    return base


def attach_targets(
    snapshot: pd.DataFrame,
    transactions: pd.DataFrame,
    cutoff: str | pd.Timestamp,
    purchase_horizon_days: int = 60,
    value_horizon_days: int = 90,
) -> pd.DataFrame:
    """Attach strictly post-cutoff purchase, churn, and value outcomes."""
    if snapshot.empty:
        return snapshot
    snapshot_date = pd.Timestamp(cutoff)
    purchase_end = snapshot_date + pd.Timedelta(days=purchase_horizon_days)
    value_end = snapshot_date + pd.Timedelta(days=value_horizon_days)
    future = transactions.loc[
        transactions["invoice_date"].ge(snapshot_date) & transactions["invoice_date"].lt(value_end)
    ]
    purchased = (
        future.loc[future["invoice_date"].lt(purchase_end)]
        .groupby("customer_id")["invoice_id"]
        .nunique()
        .gt(0)
        .astype(int)
    )
    value = future.groupby("customer_id")["revenue"].sum()
    result = snapshot.copy()
    result["purchased_60d"] = result["customer_id"].map(purchased).fillna(0).astype(int)
    result["churn_60d"] = 1 - result["purchased_60d"]
    result["future_value_90d"] = result["customer_id"].map(value).fillna(0).clip(lower=0)
    result["label_window_start"] = snapshot_date
    result["label_window_end"] = value_end
    return result


def build_snapshot_dataset(
    transactions: pd.DataFrame,
    prediction_config: dict[str, object],
    feature_config: dict[str, object],
) -> pd.DataFrame:
    """Build ordered train/validation/test snapshots from configured cutoffs."""
    snapshots: list[pd.DataFrame] = []
    for split in ("train", "validation", "test"):
        for cutoff in prediction_config[f"{split}_cutoffs"]:
            LOGGER.info("Building %s snapshot at %s", split, cutoff)
            feature_frame = build_customer_snapshot(
                transactions,
                cutoff,
                observation_days=int(prediction_config["observation_days"]),
                minimum_history_days=int(prediction_config["minimum_history_days"]),
                rolling_windows=feature_config["rolling_windows"],
                decay_half_life_days=int(feature_config["decay_half_life_days"]),
                inactivity_days=int(feature_config["inactivity_days"]),
            )
            labelled = attach_targets(
                feature_frame,
                transactions,
                cutoff,
                purchase_horizon_days=int(prediction_config["purchase_horizon_days"]),
                value_horizon_days=int(prediction_config["value_horizon_days"]),
            )
            labelled["split"] = split
            snapshots.append(labelled)
    if not snapshots:
        raise ValueError("No snapshots were produced; check dataset dates and configured cutoffs")
    result = pd.concat(snapshots, ignore_index=True)
    split_order = pd.Categorical(result["split"], ["train", "validation", "test"], ordered=True)
    return (
        result.assign(split=split_order)
        .sort_values(["snapshot_date", "customer_id"])
        .reset_index(drop=True)
    )


def model_feature_columns(frame: pd.DataFrame) -> list[str]:
    """Return predictor columns, explicitly excluding identifiers and labels."""
    excluded = set(IDENTIFIER_COLUMNS + TARGET_COLUMNS + ["label_window_start", "label_window_end"])
    return [column for column in frame.columns if column not in excluded]


def assert_temporal_integrity(frame: pd.DataFrame) -> None:
    """Fail fast on target-window overlap or non-chronological splits."""
    if not (frame["label_window_start"] == frame["snapshot_date"]).all():
        raise AssertionError("Targets must begin at the feature snapshot boundary")
    dates = frame.groupby("split", observed=True)["snapshot_date"].agg(["min", "max"])
    if not (dates.loc["train", "max"] < dates.loc["validation", "min"]):
        raise AssertionError("Training cutoffs overlap validation cutoffs")
    if not (dates.loc["validation", "max"] < dates.loc["test", "min"]):
        raise AssertionError("Validation cutoffs overlap test cutoffs")


def feature_dictionary(frame: pd.DataFrame) -> pd.DataFrame:
    """Create a machine-readable feature dictionary."""
    rows = []
    for feature in model_feature_columns(frame):
        description = FEATURE_CATALOG.get(feature)
        if description is None and feature.startswith("orders_"):
            description = f"Distinct invoices in the trailing {feature.removeprefix('orders_')}."
        if description is None and feature.startswith("spend_"):
            description = f"Revenue in the trailing {feature.removeprefix('spend_')}."
        rows.append(
            {
                "feature": feature,
                "dtype": str(frame[feature].dtype),
                "description": description or "Engineered customer behavior feature.",
                "available_at_score_time": True,
            }
        )
    return pd.DataFrame(rows)
