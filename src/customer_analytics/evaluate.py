"""Model, calibration, ranking, and business-oriented evaluation."""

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
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

sns.set_theme(style="whitegrid", context="talk")


def classification_metrics(
    y_true: pd.Series | np.ndarray,
    probability: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | list[list[int]]]:
    """Compute discrimination, calibration, threshold, and lift metrics."""
    truth = np.asarray(y_true).astype(int)
    prediction = probability >= threshold
    order = np.argsort(-probability)
    top_n = max(1, int(np.ceil(len(truth) * 0.10)))
    prevalence = truth.mean()
    lift_at_10 = truth[order[:top_n]].mean() / prevalence if prevalence else 0.0
    return {
        "roc_auc": float(roc_auc_score(truth, probability)),
        "pr_auc": float(average_precision_score(truth, probability)),
        "precision": float(precision_score(truth, prediction, zero_division=0)),
        "recall": float(recall_score(truth, prediction, zero_division=0)),
        "f1": float(f1_score(truth, prediction, zero_division=0)),
        "brier_score": float(brier_score_loss(truth, probability)),
        "lift_at_10pct": float(lift_at_10),
        "threshold": float(threshold),
        "prevalence": float(prevalence),
        "confusion_matrix": confusion_matrix(truth, prediction).tolist(),
    }


def threshold_profit_curve(
    y_true: pd.Series | np.ndarray,
    probability: np.ndarray,
    annual_value: pd.Series | np.ndarray,
    contact_cost: float,
    offer_cost: float,
    save_rate: float,
    margin_rate: float,
) -> pd.DataFrame:
    """Evaluate expected incremental profit across decision thresholds.

    Value is capped before this function by the caller. Expected benefit is
    counted only for customers who truly churned in the evaluation period;
    this makes the curve an honest retrospective policy evaluation.
    """
    truth = np.asarray(y_true).astype(int)
    value = np.asarray(annual_value).clip(min=0)
    rows = []
    for threshold in np.linspace(0.05, 0.95, 91):
        contact = probability >= threshold
        benefit = (contact * truth * value * margin_rate * save_rate).sum()
        cost = contact.sum() * (contact_cost + offer_cost)
        rows.append(
            {
                "threshold": threshold,
                "customers_contacted": int(contact.sum()),
                "expected_retained_margin": benefit,
                "campaign_cost": cost,
                "expected_incremental_profit": benefit - cost,
            }
        )
    return pd.DataFrame(rows)


def optimal_threshold(profit_curve: pd.DataFrame) -> float:
    """Select the profit-maximising threshold, preferring a higher tie value."""
    ordered = profit_curve.sort_values(
        ["expected_incremental_profit", "threshold"], ascending=[False, False]
    )
    return float(ordered.iloc[0]["threshold"])


def cumulative_gain_frame(y_true: pd.Series | np.ndarray, probability: np.ndarray) -> pd.DataFrame:
    """Return cumulative gain and lift as the contacted population grows."""
    frame = pd.DataFrame({"actual": np.asarray(y_true), "score": probability}).sort_values(
        "score", ascending=False
    )
    frame["population_fraction"] = np.arange(1, len(frame) + 1) / len(frame)
    positives = frame["actual"].sum()
    frame["gain"] = frame["actual"].cumsum() / positives if positives else 0
    frame["lift"] = frame["gain"] / frame["population_fraction"]
    return frame


def save_evaluation_plots(
    y_true: pd.Series | np.ndarray,
    probability: np.ndarray,
    profit_curve: pd.DataFrame,
    output_dir: str | Path,
    prefix: str = "test",
    threshold: float = 0.5,
) -> None:
    """Write publication-quality ROC, PR, calibration, gain, and profit plots."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    truth = np.asarray(y_true)

    fpr, tpr, _ = roc_curve(truth, probability)
    precision, recall, _ = precision_recall_curve(truth, probability)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(fpr, tpr, color="#2563EB", linewidth=3)
    axes[0].plot([0, 1], [0, 1], "--", color="grey")
    axes[0].set(title="ROC curve", xlabel="False-positive rate", ylabel="True-positive rate")
    axes[1].plot(recall, precision, color="#7C3AED", linewidth=3)
    axes[1].axhline(truth.mean(), linestyle="--", color="grey")
    axes[1].set(title="Precision–recall curve", xlabel="Recall", ylabel="Precision")
    fig.tight_layout()
    fig.savefig(output / f"{prefix}_roc_pr.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    observed, predicted = calibration_curve(truth, probability, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(predicted, observed, marker="o", linewidth=3, color="#0891B2")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set(
        title="Probability calibration", xlabel="Mean predicted risk", ylabel="Observed churn rate"
    )
    fig.tight_layout()
    fig.savefig(output / f"{prefix}_calibration.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    matrix = confusion_matrix(truth, probability >= threshold)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=",d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Active", "Churn"],
        yticklabels=["Active", "Churn"],
        ax=ax,
    )
    ax.set(
        title=f"Confusion matrix at locked threshold {threshold:.2f}",
        xlabel="Predicted",
        ylabel="Observed",
    )
    fig.tight_layout()
    fig.savefig(output / f"{prefix}_confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    gain = cumulative_gain_frame(truth, probability)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(gain["population_fraction"], gain["gain"], linewidth=3, color="#059669")
    axes[0].plot([0, 1], [0, 1], "--", color="grey")
    axes[0].set(title="Cumulative gain", xlabel="Population contacted", ylabel="Churners captured")
    axes[1].plot(gain["population_fraction"], gain["lift"], linewidth=3, color="#EA580C")
    axes[1].axhline(1, linestyle="--", color="grey")
    axes[1].set(title="Lift", xlabel="Population contacted", ylabel="Lift over random")
    fig.tight_layout()
    fig.savefig(output / f"{prefix}_gain_lift.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        profit_curve["threshold"],
        profit_curve["expected_incremental_profit"],
        linewidth=3,
        color="#BE123C",
    )
    best = profit_curve.loc[profit_curve["expected_incremental_profit"].idxmax()]
    ax.scatter(best["threshold"], best["expected_incremental_profit"], s=100, color="#111827")
    ax.set(
        title="Retention policy profit curve",
        xlabel="Churn-risk threshold",
        ylabel="Expected incremental profit (£)",
    )
    fig.tight_layout()
    fig.savefig(output / f"{prefix}_profit_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def permutation_importance_frame(
    model: object,
    features: pd.DataFrame,
    target: pd.Series,
    random_seed: int = 42,
    repeats: int = 5,
) -> pd.DataFrame:
    """Compute model-agnostic importance against PR-AUC."""
    result = permutation_importance(
        model,
        features,
        target,
        scoring="average_precision",
        n_repeats=repeats,
        random_state=random_seed,
        n_jobs=1,
    )
    return pd.DataFrame(
        {
            "feature": features.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)


def save_importance_plot(
    importance: pd.DataFrame, output_path: str | Path, top_n: int = 20
) -> None:
    """Save a horizontal model-agnostic importance chart."""
    selected = importance.head(top_n).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(selected["feature"], selected["importance_mean"], color="#4F46E5")
    ax.set(title="Permutation importance", xlabel="Decrease in validation PR-AUC")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
