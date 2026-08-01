"""A/B-test design for validating the retention policy causally."""

from __future__ import annotations

import math
from statistics import NormalDist


def two_proportion_sample_size(
    baseline_rate: float,
    minimum_detectable_effect: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Approximate per-arm sample size for a two-sided proportion test."""
    treatment_rate = baseline_rate + minimum_detectable_effect
    pooled = (baseline_rate + treatment_rate) / 2
    z_alpha = NormalDist().inv_cdf(1 - alpha / 2)
    z_power = NormalDist().inv_cdf(power)
    numerator = (
        z_alpha * math.sqrt(2 * pooled * (1 - pooled))
        + z_power
        * math.sqrt(baseline_rate * (1 - baseline_rate) + treatment_rate * (1 - treatment_rate))
    ) ** 2
    return math.ceil(numerator / minimum_detectable_effect**2)


def experiment_design(
    baseline_purchase_rate: float,
    weekly_eligible_customers: int,
    minimum_detectable_effect: float = 0.04,
) -> dict[str, object]:
    """Produce a practical randomised experiment specification."""
    per_arm = two_proportion_sample_size(baseline_purchase_rate, minimum_detectable_effect)
    total = per_arm * 2
    weeks = max(2, math.ceil(total / max(weekly_eligible_customers, 1)))
    return {
        "hypothesis": "Targeted retention outreach increases 60-day repeat purchase without destroying margin.",
        "population": "Customers selected by the locked risk × value policy at scoring time.",
        "treatment": "Policy-assigned outreach and offer.",
        "control": "Business-as-usual communication; no campaign-specific offer.",
        "randomisation": "1:1 customer-level randomisation, stratified by persona and risk decile.",
        "primary_metric": "60-day repeat-purchase rate (intention-to-treat).",
        "secondary_metrics": [
            "90-day contribution margin per eligible customer",
            "90-day revenue",
            "unsubscribe rate",
            "discount cost",
        ],
        "baseline_purchase_rate": baseline_purchase_rate,
        "minimum_detectable_effect_absolute": minimum_detectable_effect,
        "alpha": 0.05,
        "power": 0.80,
        "sample_size_per_arm": per_arm,
        "total_sample_size": total,
        "expected_duration_weeks": weeks,
        "success_criteria": "Primary metric improves at two-sided p<0.05 and incremental contribution margin is positive.",
        "analysis": "Two-proportion z-test plus covariate-adjusted logistic regression; report risk difference and 95% CI.",
        "guardrails": ["unsubscribe rate", "gross-margin dilution", "customer complaints"],
        "biases_and_threats": [
            "Cross-device identity contamination",
            "Concurrent marketing campaigns",
            "Offer spillover between customers",
            "Seasonality during the 60-day outcome window",
            "Non-compliance with assigned outreach",
            "Repeated testing before the fixed horizon closes",
        ],
    }
