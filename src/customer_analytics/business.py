"""Turn risk and value scores into a constrained retention decision."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_retention_policy(
    scores: pd.DataFrame,
    segment_assignments: pd.DataFrame,
    business_config: dict[str, float],
    threshold: float,
) -> pd.DataFrame:
    """Prioritise customers by expected incremental profit under a contact cap."""
    policy = scores.merge(
        segment_assignments[["customer_id", "snapshot_date", "persona"]],
        on=["customer_id", "snapshot_date"],
        how="left",
    )
    margin = float(business_config["margin_rate"])
    save_rate = float(business_config["save_rate"])
    total_cost = float(business_config["contact_cost"]) + float(business_config["offer_cost"])
    # The revenue model estimates unconditional value, which properly falls as
    # churn risk rises. Campaign economics need a distinct proxy for value if
    # the customer remains active. With no treatment data, a capped historical
    # 90-day revenue run rate is transparent and auditable.
    run_rate_90d = policy["historical_clv"].clip(lower=0) * 90 / 365.25
    value_cap = run_rate_90d.quantile(float(business_config["value_cap_quantile"]))
    policy["potential_value_if_active_90d"] = run_rate_90d.clip(upper=value_cap)
    policy["expected_recovered_revenue"] = (
        policy["churn_probability"] * policy["potential_value_if_active_90d"] * save_rate
    )
    policy["expected_incremental_profit"] = (
        policy["expected_recovered_revenue"] * margin - total_cost
    )
    policy["priority_score"] = policy["churn_probability"] * policy["potential_value_if_active_90d"]
    eligible = policy["churn_probability"].ge(threshold) & policy["expected_incremental_profit"].gt(
        0
    )
    contact_limit = max(1, int(np.floor(len(policy) * float(business_config["max_contact_rate"]))))
    selected_index = policy.loc[eligible].nlargest(contact_limit, "priority_score").index
    policy["contact"] = False
    policy.loc[selected_index, "contact"] = True
    policy["intervention"] = "No contact"
    policy.loc[policy["contact"], "intervention"] = "Personalised email + offer"
    policy.loc[
        policy["contact"] & policy["persona"].isin(["Champions", "At-risk VIPs"]),
        "intervention",
    ] = "VIP concierge outreach"
    policy.loc[policy["contact"] & policy["persona"].eq("Hibernating"), "intervention"] = (
        "Low-cost win-back email"
    )
    policy["policy_reason"] = np.where(
        policy["contact"],
        "Positive expected profit within contact budget",
        "Below risk/value/profit threshold or outside contact budget",
    )
    return policy.sort_values("priority_score", ascending=False)


def policy_summary(
    policy: pd.DataFrame, business_config: dict[str, float]
) -> dict[str, float | int]:
    """Aggregate business impact of the recommended policy."""
    contacted = policy.loc[policy["contact"]]
    unit_cost = float(business_config["contact_cost"]) + float(business_config["offer_cost"])
    campaign_cost = len(contacted) * unit_cost
    recovered_revenue = contacted["expected_recovered_revenue"].sum()
    profit = contacted["expected_incremental_profit"].sum()
    return {
        "customers_scored": len(policy),
        "customers_contacted": len(contacted),
        "contact_rate": len(contacted) / len(policy) if len(policy) else 0,
        "expected_recovered_revenue": recovered_revenue,
        "expected_incremental_profit": profit,
        "campaign_cost": campaign_cost,
        "expected_roi": profit / campaign_cost if campaign_cost else 0,
    }
