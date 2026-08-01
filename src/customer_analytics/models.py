"""Fair model comparison, temporal tuning, and final model fitting."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from customer_analytics.evaluate import (
    classification_metrics,
    optimal_threshold,
    threshold_profit_curve,
)
from customer_analytics.feature_engineering import model_feature_columns

LOGGER = logging.getLogger(__name__)

# Avoid platform-specific physical-core probing in restricted containers while
# retaining deterministic threaded estimators.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))


@dataclass
class TrainingResult:
    """Artifacts produced by the model-selection workflow."""

    churn_model: BaseEstimator
    value_model: BaseEstimator
    comparison: pd.DataFrame
    threshold: float
    test_scores: pd.DataFrame
    test_metrics: dict[str, Any]
    profit_curve: pd.DataFrame
    features: list[str]
    selected_model: str
    tuning_summary: dict[str, Any]


def build_preprocessor(frame: pd.DataFrame, features: list[str]) -> ColumnTransformer:
    """Build one reusable preprocessing graph for every candidate model."""
    categorical = [
        column for column in features if not pd.api.types.is_numeric_dtype(frame[column])
    ]
    numeric = [column for column in features if column not in categorical]
    numeric_pipeline = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric),
            ("categorical", categorical_pipeline, categorical),
        ],
        remainder="drop",
    )


def _optional_factories(seed: int) -> dict[str, Callable[[], BaseEstimator]]:
    factories: dict[str, Callable[[], BaseEstimator]] = {}
    try:
        from xgboost import XGBClassifier

        factories["xgboost"] = lambda: XGBClassifier(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=seed,
        )
    except ImportError:
        LOGGER.warning("xgboost is not installed; candidate will be skipped")
    try:
        from lightgbm import LGBMClassifier

        factories["lightgbm"] = lambda: LGBMClassifier(
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            verbosity=-1,
            n_jobs=-1,
            random_state=seed,
        )
    except ImportError:
        LOGGER.warning("lightgbm is not installed; candidate will be skipped")
    try:
        from catboost import CatBoostClassifier

        factories["catboost"] = lambda: CatBoostClassifier(
            iterations=250,
            depth=6,
            learning_rate=0.05,
            verbose=False,
            random_seed=seed,
            thread_count=-1,
        )
    except ImportError:
        LOGGER.warning("catboost is not installed; candidate will be skipped")
    return factories


def candidate_factories(seed: int) -> dict[str, Callable[[], BaseEstimator]]:
    """Return required baselines and installed gradient-boosting models."""
    factories: dict[str, Callable[[], BaseEstimator]] = {
        "dummy": lambda: DummyClassifier(strategy="prior"),
        "logistic_regression": lambda: LogisticRegression(
            C=1.0, max_iter=2000, class_weight="balanced", random_state=seed
        ),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=250,
            min_samples_leaf=8,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        ),
    }
    factories.update(_optional_factories(seed))
    return factories


def temporal_cv_splits(
    snapshot_dates: pd.Series, max_splits: int = 4
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create expanding-window folds without dividing a snapshot date."""
    dates = pd.to_datetime(snapshot_dates).reset_index(drop=True)
    unique_dates = sorted(dates.unique())
    if len(unique_dates) < 3:
        raise ValueError("At least three training snapshot dates are required for temporal CV")
    validation_dates = unique_dates[1:][-max_splits:]
    splits = []
    for validation_date in validation_dates:
        train_indices = np.flatnonzero(dates.lt(validation_date).to_numpy())
        validation_indices = np.flatnonzero(dates.eq(validation_date).to_numpy())
        if len(train_indices) and len(validation_indices):
            splits.append((train_indices, validation_indices))
    return splits


def tune_logistic_temporally(
    model: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
    snapshot_dates: pd.Series,
    iterations: int,
    seed: int,
) -> tuple[Pipeline, dict[str, Any]]:
    """Tune logistic regularisation on expanding temporal folds."""
    search = RandomizedSearchCV(
        model,
        param_distributions={
            "classifier__C": np.logspace(-3, 2, 80),
            "classifier__class_weight": [None, "balanced"],
        },
        n_iter=iterations,
        scoring="average_precision",
        cv=temporal_cv_splits(snapshot_dates),
        random_state=seed,
        # CV parallelism is intentionally single-process for portability in
        # restricted containers; candidate estimators may still use threads.
        n_jobs=1,
        refit=True,
    )
    search.fit(features, target)
    return search.best_estimator_, {
        "method": "RandomizedSearchCV",
        "cross_validation": "expanding snapshot-date folds",
        "best_average_precision": float(search.best_score_),
        "best_params": search.best_params_,
        "iterations": iterations,
    }


def _cap_rows(frame: pd.DataFrame, maximum: int, seed: int) -> pd.DataFrame:
    if len(frame) <= maximum:
        return frame
    return (
        frame.groupby("snapshot_date", group_keys=False)
        .apply(
            lambda group: group.sample(
                max(1, int(maximum * len(group) / len(frame))), random_state=seed
            )
        )
        .reset_index(drop=True)
    )


def train_and_select(
    snapshots: pd.DataFrame,
    modeling_config: dict[str, Any],
    business_config: dict[str, Any],
    seed: int = 42,
) -> TrainingResult:
    """Compare models on validation, lock policy, then evaluate once on test."""
    target_name = str(modeling_config["target"])
    features = model_feature_columns(snapshots)
    train = (
        _cap_rows(
            snapshots.loc[snapshots["split"] == "train"].copy(),
            int(modeling_config["max_training_rows"]),
            seed,
        )
        .sort_values("snapshot_date")
        .reset_index(drop=True)
    )
    validation = snapshots.loc[snapshots["split"] == "validation"].copy()
    test = snapshots.loc[snapshots["split"] == "test"].copy()
    if (
        min(
            train[target_name].nunique(),
            validation[target_name].nunique(),
            test[target_name].nunique(),
        )
        < 2
    ):
        raise ValueError("Every temporal split must contain both churn classes")

    preprocessor = build_preprocessor(train, features)
    all_factories = candidate_factories(seed)
    requested = list(modeling_config["models"])
    fitted: dict[str, Pipeline] = {}
    records: list[dict[str, Any]] = []
    for name in requested:
        if name not in all_factories:
            records.append({"model": name, "status": "skipped_not_installed"})
            continue
        LOGGER.info("Fitting candidate model: %s", name)
        started = time.perf_counter()
        pipeline = Pipeline(
            [("preprocessor", clone(preprocessor)), ("classifier", all_factories[name]())]
        )
        try:
            pipeline.fit(train[features], train[target_name])
            probability = pipeline.predict_proba(validation[features])[:, 1]
            metrics = classification_metrics(validation[target_name], probability)
            records.append(
                {
                    "model": name,
                    "status": "fitted",
                    "fit_seconds": time.perf_counter() - started,
                    **{key: value for key, value in metrics.items() if not isinstance(value, list)},
                }
            )
            fitted[name] = pipeline
        except Exception as error:  # Optional libraries vary across platforms.
            LOGGER.exception("Candidate %s failed", name)
            records.append({"model": name, "status": f"failed: {type(error).__name__}"})

    logistic = fitted.get("logistic_regression")
    tuning_summary: dict[str, Any] = {"status": "not_run"}
    if logistic is not None:
        LOGGER.info("Running temporal hyperparameter search")
        tuned, tuning_summary = tune_logistic_temporally(
            clone(logistic),
            train[features],
            train[target_name],
            train["snapshot_date"],
            int(modeling_config["random_search_iterations"]),
            seed,
        )
        tuned_probability = tuned.predict_proba(validation[features])[:, 1]
        tuned_metrics = classification_metrics(validation[target_name], tuned_probability)
        records.append(
            {
                "model": "logistic_regression_tuned",
                "status": "fitted",
                "fit_seconds": np.nan,
                **{
                    key: value
                    for key, value in tuned_metrics.items()
                    if not isinstance(value, list)
                },
            }
        )
        fitted["logistic_regression_tuned"] = tuned

    comparison = pd.DataFrame(records)
    successful = comparison.loc[comparison["status"].eq("fitted")].sort_values(
        ["pr_auc", "brier_score"], ascending=[False, True]
    )
    if successful.empty:
        raise RuntimeError("No candidate model trained successfully")
    selected_name = str(successful.iloc[0]["model"])
    selected_validation_model = fitted[selected_name]
    validation_probability = selected_validation_model.predict_proba(validation[features])[:, 1]
    cap = validation["historical_clv"].quantile(float(business_config["value_cap_quantile"]))
    validation_curve = threshold_profit_curve(
        validation[target_name],
        validation_probability,
        validation["historical_clv"].clip(upper=cap),
        contact_cost=float(business_config["contact_cost"]),
        offer_cost=float(business_config["offer_cost"]),
        save_rate=float(business_config["save_rate"]),
        margin_rate=float(business_config["margin_rate"]),
    )
    threshold = optimal_threshold(validation_curve)

    combined = pd.concat([train, validation], ignore_index=True)
    final_model = clone(selected_validation_model).fit(combined[features], combined[target_name])
    value_model = Pipeline(
        [
            ("preprocessor", build_preprocessor(combined, features)),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=200,
                    min_samples_leaf=8,
                    max_features=0.7,
                    n_jobs=-1,
                    random_state=seed,
                ),
            ),
        ]
    )
    value_model.fit(combined[features], np.log1p(combined["future_value_90d"]))

    test_probability = final_model.predict_proba(test[features])[:, 1]
    predicted_value = np.expm1(value_model.predict(test[features])).clip(min=0)
    test_cap = test["historical_clv"].quantile(float(business_config["value_cap_quantile"]))
    test_curve = threshold_profit_curve(
        test[target_name],
        test_probability,
        test["historical_clv"].clip(upper=test_cap),
        contact_cost=float(business_config["contact_cost"]),
        offer_cost=float(business_config["offer_cost"]),
        save_rate=float(business_config["save_rate"]),
        margin_rate=float(business_config["margin_rate"]),
    )
    test_metrics = classification_metrics(test[target_name], test_probability, threshold)
    test_metrics["value_mae"] = float(
        np.mean(np.abs(test["future_value_90d"].to_numpy() - predicted_value))
    )
    baseline_value = float(combined["future_value_90d"].median())
    baseline_value_mae = float(
        np.mean(np.abs(test["future_value_90d"].to_numpy() - baseline_value))
    )
    test_metrics["value_baseline_mae"] = baseline_value_mae
    test_metrics["value_mae_improvement"] = 1 - test_metrics["value_mae"] / baseline_value_mae
    test_metrics["retrospective_annual_value_profit_scenario"] = float(
        test_curve.loc[
            test_curve["threshold"].sub(threshold).abs().idxmin(), "expected_incremental_profit"
        ]
    )

    score_columns = [
        "customer_id",
        "snapshot_date",
        "split",
        target_name,
        "future_value_90d",
        "historical_clv",
    ]
    test_scores = test[score_columns].copy()
    test_scores["churn_probability"] = test_probability
    test_scores["predicted_value_90d"] = predicted_value
    test_scores["retention_candidate"] = test_probability >= threshold
    return TrainingResult(
        churn_model=final_model,
        value_model=value_model,
        comparison=comparison,
        threshold=threshold,
        test_scores=test_scores,
        test_metrics=test_metrics,
        profit_curve=test_curve,
        features=features,
        selected_model=selected_name,
        tuning_summary=tuning_summary,
    )
