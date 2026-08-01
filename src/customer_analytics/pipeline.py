"""Command-line orchestration for the end-to-end analytics system."""

from __future__ import annotations

import argparse
import logging
from typing import Any

import joblib
import pandas as pd

from customer_analytics.business import build_retention_policy, policy_summary
from customer_analytics.config import ProjectConfig, load_config
from customer_analytics.data_loader import load_transactions
from customer_analytics.eda import generate_eda
from customer_analytics.evaluate import (
    permutation_importance_frame,
    save_evaluation_plots,
    save_importance_plot,
)
from customer_analytics.experiment import experiment_design
from customer_analytics.explain import save_shap_summary
from customer_analytics.feature_engineering import (
    assert_temporal_integrity,
    build_snapshot_dataset,
    feature_dictionary,
)
from customer_analytics.models import TrainingResult, train_and_select
from customer_analytics.preprocessing import clean_transactions
from customer_analytics.segmentation import segment_customers
from customer_analytics.utils import configure_logging, set_seed, write_json

LOGGER = logging.getLogger(__name__)


def preprocess(config: ProjectConfig) -> tuple[pd.DataFrame, dict[str, object]]:
    """Load, clean, persist, and profile transaction data."""
    raw = load_transactions(config.path("data", "raw_path"))
    transactions, quality = clean_transactions(raw)
    processed_path = config.path("data", "processed_transactions_path")
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    transactions.to_parquet(processed_path, index=False)
    write_json(quality.to_dict(), config.root / "reports/data_quality.json")
    return transactions, quality.to_dict()


def make_features(config: ProjectConfig) -> pd.DataFrame:
    """Materialise and validate customer snapshot features."""
    processed = config.path("data", "processed_transactions_path")
    transactions = pd.read_parquet(processed) if processed.exists() else preprocess(config)[0]
    snapshots = build_snapshot_dataset(
        transactions,
        config.section("prediction"),
        config.section("features"),
    )
    assert_temporal_integrity(snapshots)
    feature_path = config.path("data", "feature_path")
    feature_path.parent.mkdir(parents=True, exist_ok=True)
    snapshots.to_parquet(feature_path, index=False)
    feature_dictionary(snapshots).to_csv(
        config.root / "reports/feature_dictionary.csv", index=False
    )
    split_summary = (
        snapshots.groupby("split", observed=True)
        .agg(
            rows=("customer_id", "size"),
            customers=("customer_id", "nunique"),
            first_snapshot=("snapshot_date", "min"),
            last_snapshot=("snapshot_date", "max"),
            churn_rate=("churn_60d", "mean"),
        )
        .reset_index()
    )
    split_summary.to_csv(config.root / "reports/temporal_split_summary.csv", index=False)
    return snapshots


def _markdown_experiment(design: dict[str, object]) -> str:
    secondary = "\n".join(f"- {metric}" for metric in design["secondary_metrics"])
    threats = "\n".join(f"- {threat}" for threat in design["biases_and_threats"])
    return f"""# Retention A/B Test Design

## Decision and hypothesis

{design['hypothesis']}

- **Eligible population:** {design['population']}
- **Treatment:** {design['treatment']}
- **Control:** {design['control']}
- **Randomisation:** {design['randomisation']}

## Power and duration

The fixed-horizon design uses alpha={design['alpha']}, power={design['power']}, a baseline
purchase rate of {design['baseline_purchase_rate']:.1%}, and an absolute minimum detectable
effect of {design['minimum_detectable_effect_absolute']:.1%}.

- Sample per arm: **{design['sample_size_per_arm']:,}**
- Total sample: **{design['total_sample_size']:,}**
- Expected duration: **{design['expected_duration_weeks']} weeks**

## Metrics and analysis

Primary metric: **{design['primary_metric']}**

Secondary and guardrail metrics:

{secondary}

Analysis: {design['analysis']}

Success: {design['success_criteria']}

## Threats to validity

{threats}
"""


def _write_model_card(
    config: ProjectConfig,
    result: TrainingResult,
    policy_metrics: dict[str, float | int],
) -> None:
    metrics = result.test_metrics
    content = f"""# Churn Model Card

## Intended use

Rank known retail customers for a capacity-constrained retention campaign. This model is a
decision-support tool, not a causal estimate of intervention response. A randomised test is
required before attributing recovered revenue to the campaign.

## Target and validation

`churn_60d = 1` means no valid purchase during the 60 days after a customer snapshot. All
features use events strictly before the snapshot. Candidate selection used later validation
snapshots; the test period was opened once after model and threshold selection.

## Selected model and performance

- Model: **{result.selected_model}**
- Test ROC-AUC: **{metrics['roc_auc']:.3f}**
- Test PR-AUC: **{metrics['pr_auc']:.3f}**
- Precision / recall / F1: **{metrics['precision']:.3f} / {metrics['recall']:.3f} / {metrics['f1']:.3f}**
- Brier score: **{metrics['brier_score']:.3f}**
- Lift at 10%: **{metrics['lift_at_10pct']:.2f}x**
- Locked threshold: **{result.threshold:.2f}**

## Illustrative business policy

- Customers contacted: **{policy_metrics['customers_contacted']:,}**
- Expected recovered revenue: **GBP {policy_metrics['expected_recovered_revenue']:,.0f}**
- Expected incremental profit: **GBP {policy_metrics['expected_incremental_profit']:,.0f}**
- Expected ROI: **{policy_metrics['expected_roi']:.1%}**
- Value-if-active basis: **capped historical 90-day revenue run rate**

These are scenario estimates using configured margin, save-rate, and cost assumptions—not
realised causal impact.

## Limitations and monitoring

- Product categories and discounts are proxies because UCI does not expose taxonomy or list price.
- Customers without a stable identifier cannot be scored.
- Wholesale-heavy behavior may not generalise to consumer retail.
- Monitor feature drift, calibration, PR-AUC, contact rate, segment outcomes, and realised margin.
- Refit on a rolling schedule only after the full label horizon closes.
"""
    (config.root / "reports/model_card.md").write_text(content, encoding="utf-8")


def train(config: ProjectConfig) -> TrainingResult:
    """Train, compare, explain, segment, and persist production artifacts."""
    feature_path = config.path("data", "feature_path")
    snapshots = pd.read_parquet(feature_path) if feature_path.exists() else make_features(config)
    assert_temporal_integrity(snapshots)
    seed = int(config.section("project")["random_seed"])
    result = train_and_select(
        snapshots,
        config.section("modeling"),
        config.section("business"),
        seed,
    )

    model_path = config.path("paths", "model_path")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "churn_model": result.churn_model,
            "value_model": result.value_model,
            "features": result.features,
            "threshold": result.threshold,
            "selected_model": result.selected_model,
        },
        model_path,
    )
    result.comparison.to_csv(config.path("paths", "comparison_path"), index=False)
    result.test_scores.to_csv(config.path("paths", "scores_path"), index=False)

    segmentation = segment_customers(snapshots, seed=seed)
    segmentation.profiles.to_csv(config.path("paths", "segments_path"), index=False)
    segmentation.comparison.to_csv(config.root / "reports/segmentation_comparison.csv", index=False)
    segmentation.assignments.to_csv(config.root / "reports/customer_segments.csv", index=False)

    latest_date = pd.to_datetime(result.test_scores["snapshot_date"]).max()
    latest_scores = result.test_scores.loc[
        pd.to_datetime(result.test_scores["snapshot_date"]).eq(latest_date)
    ]
    policy = build_retention_policy(
        latest_scores,
        segmentation.assignments,
        config.section("business"),
        result.threshold,
    )
    policy.to_csv(config.root / "reports/retention_policy.csv", index=False)
    policy_metrics = policy_summary(policy, config.section("business"))

    test_snapshots = snapshots.loc[snapshots["split"].eq("test")]
    save_evaluation_plots(
        test_snapshots["churn_60d"],
        result.test_scores["churn_probability"].to_numpy(),
        result.profit_curve,
        config.path("paths", "figures_dir"),
        threshold=result.threshold,
    )
    importance_sample = test_snapshots.sample(min(3000, len(test_snapshots)), random_state=seed)
    importance = permutation_importance_frame(
        result.churn_model,
        importance_sample[result.features],
        importance_sample["churn_60d"],
        random_seed=seed,
        repeats=3,
    )
    importance.to_csv(config.root / "reports/permutation_importance.csv", index=False)
    save_importance_plot(importance, config.root / "figures/permutation_importance.png")
    save_shap_summary(
        result.churn_model,
        importance_sample[result.features],
        config.root / "figures/shap_summary.png",
        seed=seed,
    )

    baseline_purchase = float(
        1 - snapshots.loc[snapshots["split"].eq("validation"), "churn_60d"].mean()
    )
    weekly_eligible = max(1, int(len(policy) / 8))
    design = experiment_design(baseline_purchase, weekly_eligible)
    write_json(design, config.root / "reports/experiment_design.json")
    (config.root / "reports/experiment_design.md").write_text(
        _markdown_experiment(design), encoding="utf-8"
    )
    metadata: dict[str, Any] = {
        "selected_model": result.selected_model,
        "target": config.section("modeling")["target"],
        "decision_threshold": result.threshold,
        "feature_count": len(result.features),
        "features": result.features,
        "test_metrics": result.test_metrics,
        "business_policy": policy_metrics,
        "tuning": result.tuning_summary,
        "training_rows": len(snapshots),
        "latest_snapshot": latest_date,
    }
    write_json(metadata, config.path("paths", "metadata_path"))
    write_json(
        {"test": result.test_metrics, "business": policy_metrics},
        config.path("paths", "metrics_path"),
    )
    _write_model_card(config, result, policy_metrics)
    return result


def report(config: ProjectConfig) -> dict[str, object]:
    """Generate dataset EDA independently of model training."""
    processed = config.path("data", "processed_transactions_path")
    transactions = pd.read_parquet(processed) if processed.exists() else preprocess(config)[0]
    summary = generate_eda(transactions, config.path("paths", "figures_dir"))
    write_json(summary, config.root / "reports/eda_summary.json")
    monthly = (
        transactions.assign(month=transactions["invoice_date"].dt.to_period("M").astype(str))
        .groupby("month")
        .agg(customers=("customer_id", "nunique"), revenue=("revenue", "sum"))
        .reset_index()
    )
    monthly.to_csv(config.root / "reports/monthly_business_summary.csv", index=False)
    return summary


def run(command: str, config_path: str = "configs/base.yaml") -> None:
    """Dispatch one reproducible pipeline stage."""
    config = load_config(config_path)
    configure_logging(str(config.section("project")["log_level"]))
    set_seed(int(config.section("project")["random_seed"]))
    if command == "preprocess":
        preprocess(config)
    elif command == "features":
        make_features(config)
    elif command == "train":
        train(config)
    elif command == "report":
        report(config)
    elif command == "all":
        preprocess(config)
        make_features(config)
        report(config)
        train(config)
    else:
        raise ValueError(f"Unknown command: {command}")


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["preprocess", "features", "train", "report", "all"])
    parser.add_argument("--config", default="configs/base.yaml")
    arguments = parser.parse_args()
    run(arguments.command, arguments.config)


if __name__ == "__main__":
    main()
