"""Reproducible exploratory and cohort analysis."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "customer-analytics-mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="talk", palette="colorblind")


def cohort_retention(transactions: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly logo retention by acquisition cohort."""
    activity = transactions[["customer_id", "invoice_date"]].drop_duplicates().copy()
    activity["activity_month"] = activity["invoice_date"].dt.to_period("M")
    activity["cohort_month"] = activity.groupby("customer_id")["activity_month"].transform("min")
    activity["cohort_index"] = (
        (activity["activity_month"].dt.year - activity["cohort_month"].dt.year) * 12
        + activity["activity_month"].dt.month
        - activity["cohort_month"].dt.month
    )
    counts = activity.groupby(["cohort_month", "cohort_index"])["customer_id"].nunique().unstack()
    return counts.div(counts[0], axis=0)


def kaplan_meier(durations: pd.Series, event_observed: pd.Series) -> pd.DataFrame:
    """Estimate a Kaplan–Meier curve with explicit right censoring."""
    observations = pd.DataFrame(
        {"duration": durations.clip(lower=0), "event": event_observed.astype(bool)}
    ).dropna()
    if observations.empty:
        return pd.DataFrame(columns=["days", "survival"])
    at_risk = len(observations)
    survival = 1.0
    rows = [{"days": 0.0, "survival": 1.0}]
    for duration, group in observations.groupby("duration", sort=True):
        events = int(group["event"].sum())
        censored = len(group) - events
        if events:
            survival *= 1 - events / at_risk
            rows.append({"days": float(duration), "survival": survival})
        at_risk -= events + censored
    return pd.DataFrame(rows)


def generate_eda(transactions: pd.DataFrame, output_dir: str | Path) -> dict[str, object]:
    """Generate publication-quality distribution, seasonality, cohort, and survival plots."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    invoices = (
        transactions.groupby(["customer_id", "invoice_id"], observed=True)
        .agg(invoice_date=("invoice_date", "min"), revenue=("revenue", "sum"))
        .reset_index()
    )
    customer = invoices.groupby("customer_id").agg(
        first_purchase=("invoice_date", "min"),
        last_purchase=("invoice_date", "max"),
        frequency=("invoice_id", "nunique"),
        revenue=("revenue", "sum"),
    )
    customer["lifetime_days"] = (
        customer["last_purchase"] - customer["first_purchase"]
    ).dt.total_seconds() / 86400

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sns.histplot(np.log1p(customer["revenue"]), bins=50, ax=axes[0], color="#2563EB")
    axes[0].set(title="Customer revenue", xlabel="log(1 + revenue)")
    sns.histplot(np.log1p(customer["frequency"]), bins=35, ax=axes[1], color="#7C3AED")
    axes[1].set(title="Purchase frequency", xlabel="log(1 + invoices)")
    sns.histplot(customer["lifetime_days"], bins=40, ax=axes[2], color="#059669")
    axes[2].set(title="Observed customer lifetime", xlabel="Days")
    fig.tight_layout()
    fig.savefig(output / "eda_customer_distributions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    monthly = transactions.set_index("invoice_date")["revenue"].resample("MS").sum()
    weekday = transactions.groupby(transactions["invoice_date"].dt.day_name())["revenue"].sum()
    weekday = weekday.reindex(
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    )
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    axes[0].plot(monthly.index, monthly.values, linewidth=3, color="#EA580C")
    axes[0].set(title="Monthly revenue seasonality", xlabel="Month", ylabel="Revenue (£)")
    weekday.plot.bar(ax=axes[1], color="#0891B2")
    axes[1].set(title="Revenue by weekday", xlabel="", ylabel="Revenue (£)")
    axes[1].tick_params(axis="x", rotation=40)
    fig.tight_layout()
    fig.savefig(output / "eda_seasonality.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    ordered = invoices.sort_values(["customer_id", "invoice_date"])
    ordered["interval_days"] = (
        ordered.groupby("customer_id")["invoice_date"].diff().dt.total_seconds() / 86400
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(ordered["interval_days"].clip(upper=180), bins=60, ax=ax, color="#DB2777")
    ax.set(title="Inter-purchase intervals", xlabel="Days (capped at 180)")
    fig.tight_layout()
    fig.savefig(output / "eda_purchase_intervals.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    retention = cohort_retention(transactions)
    fig, ax = plt.subplots(figsize=(14, 8))
    sns.heatmap(retention, cmap="Blues", vmin=0, vmax=1, ax=ax, cbar_kws={"label": "Retention"})
    ax.set(
        title="Monthly cohort retention",
        xlabel="Months since first purchase",
        ylabel="Acquisition cohort",
    )
    fig.tight_layout()
    fig.savefig(output / "eda_cohort_retention.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    data_end = transactions["invoice_date"].max()
    inactivity_definition = pd.Timedelta(days=90)
    event_observed = customer["last_purchase"].le(data_end - inactivity_definition)
    churn_or_censor_date = (
        customer["last_purchase"].add(inactivity_definition).where(event_observed, data_end)
    )
    survival_duration = (
        churn_or_censor_date - customer["first_purchase"]
    ).dt.total_seconds() / 86400
    survival = kaplan_meier(survival_duration, event_observed)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.step(survival["days"], survival["survival"], where="post", linewidth=3, color="#4F46E5")
    ax.set(
        title="Customer survival (Kaplan–Meier)",
        xlabel="Days since first purchase",
        ylabel="Probability not yet lapsed",
    )
    fig.tight_layout()
    fig.savefig(output / "eda_customer_survival.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {
        "transactions": len(transactions),
        "customers": int(transactions["customer_id"].nunique()),
        "invoices": int(transactions["invoice_id"].nunique()),
        "total_revenue": float(transactions["revenue"].sum()),
        "median_customer_revenue": float(customer["revenue"].median()),
        "median_orders_per_customer": float(customer["frequency"].median()),
        "median_purchase_interval_days": float(ordered["interval_days"].median()),
        "date_start": transactions["invoice_date"].min(),
        "date_end": transactions["invoice_date"].max(),
    }
