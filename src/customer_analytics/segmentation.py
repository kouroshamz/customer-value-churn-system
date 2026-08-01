"""Comparable customer segmentation and business personas."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import RobustScaler


@dataclass
class SegmentationResult:
    """Assignments, profiles, and quality metrics for segmentation methods."""

    assignments: pd.DataFrame
    profiles: pd.DataFrame
    comparison: pd.DataFrame


def _quantile_score(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    ranks = series.rank(method="first", ascending=True)
    score = pd.qcut(ranks, 5, labels=[1, 2, 3, 4, 5]).astype(int)
    return score if higher_is_better else 6 - score


def _persona(rfm: str) -> str:
    recency, frequency, monetary = (int(character) for character in rfm)
    if recency >= 4 and frequency >= 4 and monetary >= 4:
        return "Champions"
    if recency <= 2 and frequency >= 4 and monetary >= 4:
        return "At-risk VIPs"
    if recency >= 4 and frequency <= 2:
        return "Promising newcomers"
    if recency <= 2 and monetary >= 3:
        return "High-value sleepers"
    if recency <= 2 and frequency <= 2:
        return "Hibernating"
    return "Loyal regulars"


def segment_customers(
    snapshot: pd.DataFrame, seed: int = 42, clusters: int = 5
) -> SegmentationResult:
    """Compare interpretable RFM with KMeans and hierarchical clustering."""
    latest_date = pd.to_datetime(snapshot["snapshot_date"]).max()
    latest = snapshot.loc[pd.to_datetime(snapshot["snapshot_date"]).eq(latest_date)].copy()
    latest["r_score"] = _quantile_score(latest["recency_days"], higher_is_better=False)
    latest["f_score"] = _quantile_score(latest["frequency_orders"], higher_is_better=True)
    latest["m_score"] = _quantile_score(latest["monetary_value"], higher_is_better=True)
    latest["rfm_score"] = (
        latest["r_score"].astype(str)
        + latest["f_score"].astype(str)
        + latest["m_score"].astype(str)
    )
    latest["persona"] = latest["rfm_score"].map(_persona)

    cluster_features = [
        "recency_days",
        "frequency_orders",
        "monetary_value",
        "tenure_days",
        "average_order_value",
        "product_diversity",
    ]
    transformed = RobustScaler().fit_transform(np.log1p(latest[cluster_features].clip(lower=0)))
    kmeans = KMeans(n_clusters=clusters, n_init=20, random_state=seed)
    hierarchical = AgglomerativeClustering(n_clusters=clusters, linkage="ward")
    latest["kmeans_segment"] = kmeans.fit_predict(transformed)
    latest["hierarchical_segment"] = hierarchical.fit_predict(transformed)
    comparison = [
        {
            "method": "KMeans",
            "clusters": clusters,
            "silhouette": silhouette_score(transformed, latest["kmeans_segment"]),
            "interpretation": "Compact behavior groups; scalable for recurring scoring.",
        },
        {
            "method": "Hierarchical",
            "clusters": clusters,
            "silhouette": silhouette_score(transformed, latest["hierarchical_segment"]),
            "interpretation": "Nested structure; useful for exploratory taxonomy.",
        },
        {
            "method": "Rule-based RFM",
            "clusters": latest["persona"].nunique(),
            "silhouette": np.nan,
            "interpretation": "Transparent personas; easiest to operationalise with marketers.",
        },
    ]
    profile_columns = [
        "recency_days",
        "frequency_orders",
        "monetary_value",
        "tenure_days",
        "average_order_value",
        "product_diversity",
        "churn_60d",
        "future_value_90d",
    ]
    profiles = latest.groupby("persona")[profile_columns].mean().round(2)
    profiles.insert(0, "customers", latest.groupby("persona").size())
    profiles = profiles.reset_index().sort_values("monetary_value", ascending=False)
    assignments = latest[
        [
            "customer_id",
            "snapshot_date",
            "persona",
            "rfm_score",
            "kmeans_segment",
            "hierarchical_segment",
        ]
    ].copy()
    return SegmentationResult(assignments, profiles, pd.DataFrame(comparison))
