# Churn Model Card

## Intended use

Rank known retail customers for a capacity-constrained retention campaign. This model is a
decision-support tool, not a causal estimate of intervention response. A randomised test is
required before attributing recovered revenue to the campaign.

## Target and validation

`churn_60d = 1` means no valid purchase during the 60 days after a customer snapshot. All
features use events strictly before the snapshot. Candidate selection used later validation
snapshots; the test period was opened once after model and threshold selection.

## Selected model and performance

- Model: **catboost**
- Test ROC-AUC: **0.810**
- Test PR-AUC: **0.879**
- Precision / recall / F1: **0.687 / 0.999 / 0.814**
- Brier score: **0.162**
- Lift at 10%: **1.39x**
- Locked threshold: **0.05**

## Illustrative business policy

- Customers contacted: **581**
- Expected recovered revenue: **GBP 31,017**
- Expected incremental profit: **GBP 5,336**
- Expected ROI: **96.7%**
- Value-if-active basis: **capped historical 90-day revenue run rate**

These are scenario estimates using configured margin, save-rate, and cost assumptions—not
realised causal impact.

## Limitations and monitoring

- Product categories and discounts are proxies because UCI does not expose taxonomy or list price.
- Customers without a stable identifier cannot be scored.
- Wholesale-heavy behavior may not generalise to consumer retail.
- Monitor feature drift, calibration, PR-AUC, contact rate, segment outcomes, and realised margin.
- Refit on a rolling schedule only after the full label horizon closes.
