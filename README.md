# Customer Value & Churn Decision System

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![Code style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![License: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)

An end-to-end customer analytics system that answers a commercial decision—not merely a
classification question:

> **Who is likely to lapse, what are they worth, and which customers should receive a
> retention intervention under a finite budget?**

The repository turns two years of line-item transactions into leakage-safe customer snapshots,
compares churn models on future time periods, predicts 90-day value, creates interpretable
segments, and exports a ranked intervention policy. It is structured as reusable Python modules,
with tests, CI, configuration, model governance, and a pre-registered A/B-test design.

## Executive summary

- **Data:** UCI Online Retail II, 1,067,371 transactions from a UK non-store retailer (2009–2011).
- **Decision target:** no valid repeat purchase in the 60 days following a snapshot (`churn_60d`).
- **Value target:** observed revenue in the following 90 days (`future_value_90d`).
- **Validation:** expanding time-ordered training snapshots, later validation snapshots for model
  and threshold selection, and a final untouched test period.
- **Action:** contact only customers whose risk, predicted value, and expected margin clear the
  intervention cost, capped at 20% of the scored population.
- **Causal caveat:** scenario ROI is not claimed as realised uplift; the included randomised test
  is the mechanism for validating incremental impact.

## Measured holdout results

The committed report artifacts below come from a full run on the public UCI workbook—not the
synthetic smoke-test generator.

| Test-period result | Value |
|---|---:|
| Customer snapshots | 12,053 |
| Churn prevalence | 67.0% |
| Selected model | CatBoost |
| ROC-AUC | 0.810 |
| PR-AUC | 0.879 |
| Brier score | 0.162 |
| Lift at top 10% | 1.39x |
| 90-day value MAE | GBP 378 |
| Value MAE improvement vs median baseline | 29.8% |

CatBoost narrowly led the validation comparison (PR-AUC 0.885), with Random Forest effectively
tied (0.884); that closeness is reported rather than overstated. At the locked profit threshold,
recall is 99.9% and precision 68.7%. Capacity and positive expected profit therefore do the final
policy filtering: under the deliberately conservative assumptions, 581 of the latest 4,028
customers are contacted, with GBP 31,017 expected recovered revenue, GBP 5,336 expected
incremental profit, and 96.7% expected profit-on-cost. Campaign value uses a capped historical
90-day run rate as an explicit proxy for value *if retained*; it is kept separate from the evaluated
unconditional revenue forecast. These are scenario estimates awaiting the A/B test, not causal
claims.

All measured decision artifacts are available in [`reports/`](reports/README.md).

## System architecture

```mermaid
flowchart LR
    A[UCI Online Retail II\nraw workbook] --> B[Schema validation\nquality audit]
    B --> C[Valid purchases\nreturns flagged]
    C --> D[Customer snapshots\nfeatures before cutoff]
    D --> E[60-day churn\n90-day value labels]
    E --> F[Temporal train /\nvalidation / test]
    F --> G[Model comparison\n+ temporal tuning]
    G --> H[Calibration, lift,\nSHAP, profit curve]
    D --> I[RFM + KMeans +\nhierarchical segments]
    H --> J[Risk x value x cost\nretention policy]
    I --> J
    J --> K[Randomised A/B test\ncausal measurement]
```

## Why this target?

Online Retail II has purchases, not contract cancellations. Churn is therefore a **behavioral
lapse**: a customer is labelled `1` when they make no positive, non-cancelled purchase in the 60
days after a snapshot. Sixty days is long enough to capture typical reorder cycles while keeping
the label actionable. A separate 90-day revenue target prevents the common mistake of treating
every likely churner as equally valuable.

The definition is intentionally configurable. In production, the horizon should be selected with
category purchase cycles and intervention lead time—not by whichever definition gives the highest
ROC-AUC.

## Leakage-safe temporal design

Random row splits are invalid for behavioral transaction data: they teach the model from future
seasonality, later customer states, and potentially later snapshots of the same customer. This
project enforces event-time boundaries:

```text
<------- observation window -------|------ outcomes ------>
                                    snapshot
features: invoice_time < snapshot  | purchase: [0, 60d)
                                    | value:    [0, 90d)

earlier snapshots  -> training -> later validation -> final test snapshots
```

Cutoffs are defined in [`configs/base.yaml`](configs/base.yaml). Hyperparameter search uses
expanding snapshot-date folds and never splits customers from the same snapshot date across a
fold. Automated tests mutate future revenue and confirm that historical features remain unchanged.

## Feature engineering

All predictors are available at scoring time. The pipeline includes:

| Family | Examples |
|---|---|
| RFM and tenure | recency, invoice frequency, monetary value, first-purchase tenure, AOV |
| Cadence | mean/std purchase interval, 30-day velocity, inactivity, prior lapse flag |
| Rolling behavior | 30/60/90/180-day orders and spend, window-over-window growth |
| Trend and lag | recent-versus-prior spend/order trend, historical annualised CLV |
| Breadth | unique SKUs, product diversity, description-prefix category diversity |
| Context | country, weekend ratio, cyclic seasonality |
| Price response | discount proxy relative to each SKU's historical median price |
| Advanced behavior | exponential recency decay and monthly-spend volatility |

The complete generated data dictionary is `reports/feature_dictionary.csv`. Category and discount
fields are labelled **proxies**, because UCI does not provide a product taxonomy, list price, or
promotion flag.

## Modeling and evaluation

Candidates are fitted through one shared preprocessing graph for fair comparison:

- prevalence dummy baseline;
- regularised logistic regression;
- random forest;
- XGBoost, LightGBM, and CatBoost when the advanced dependencies are installed.

Logistic regularisation is tuned with random search over expanding temporal folds. Candidate
selection uses validation PR-AUC with calibration as a tie-breaker. The locked winner is refit on
train + validation and opened once on the test period.

The evaluation suite reports ROC-AUC, PR-AUC, precision, recall, F1, Brier score, confusion matrix,
calibration, lift, cumulative gain, permutation importance, SHAP, value MAE, threshold profit, and
expected retained revenue. PR-AUC and lift are prioritised because campaign value comes from
ranking a limited contact list, not from accuracy at an arbitrary 0.5 threshold.

![Customer behavior distributions](figures/eda_customer_distributions.png)

![Test discrimination](figures/test_roc_pr.png)

![Permutation importance](figures/permutation_importance.png)

## Segmentation and interventions

Rule-based RFM personas are compared with KMeans and hierarchical clusters. RFM is retained for
activation because a marketer can explain and audit it; unsupervised silhouette scores are
reported rather than used as proof of business value.

| Persona | Interpretation | Default action |
|---|---|---|
| Champions | recent, frequent, high-value | loyalty recognition; avoid unnecessary discounts |
| At-risk VIPs | valuable and historically frequent, now inactive | concierge outreach |
| High-value sleepers | valuable but recently inactive | personalised win-back offer |
| Loyal regulars | stable mid-range cadence | loyalty programme / replenishment prompt |
| Promising newcomers | recent with limited history | onboarding and second-order journey |
| Hibernating | old, infrequent, lower-value | low-cost email only when expected profit is positive |

The exported policy separates **prediction** (risk and value) from **decisioning** (margin, assumed
save rate, contact/offer cost, and capacity). All assumptions live in configuration and can be
stress-tested without retraining.

## Experiment design

The system does not confuse model accuracy with treatment effectiveness. The generated
[`experiment_design.md`](reports/experiment_design.md) specifies:

- 1:1 customer-level randomisation, stratified by persona and risk decile;
- a 60-day repeat-purchase primary metric;
- contribution margin, unsubscribe rate, and discount cost guardrails;
- a fixed sample size and horizon; and
- intention-to-treat analysis with confidence intervals and threats to validity.

## Reproduce locally

Python 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[advanced,dev]"
python scripts/download_data.py
python -m customer_analytics.pipeline all
pytest
```

For a dependency-lock-style installation, use `pip install -r requirements.txt && pip install -e .`.
For a fast offline smoke test, run `python scripts/generate_sample_data.py` instead of downloading
UCI data. The synthetic generator is never presented as model evidence.

Common stage commands:

```bash
make download       # idempotent UCI download
make features       # clean data + materialise customer snapshots as needed
make train          # compare, tune, score, segment, explain, and export policy
make report         # EDA/cohort/survival figures
make test           # unit tests and leakage assertions
make lint           # Ruff and Black checks
```

## Repository structure

```text
.
├── configs/                 # horizons, cutoffs, model, and business assumptions
├── data/                    # data contract; raw/processed artifacts are gitignored
├── figures/                 # generated publication-quality charts
├── models/                  # model bundle and governance metadata
├── notebooks/               # thin executive review; no production logic
├── reports/                 # metrics, data quality, policy, feature dictionary, model card
├── scripts/                 # public-data download and synthetic smoke-data generator
├── src/customer_analytics/  # modular production pipeline
├── tests/                   # feature, leakage, policy, and statistics tests
├── .github/workflows/       # CI quality gate
├── environment.yml
├── pyproject.toml
└── requirements.txt
```

## Production considerations

For scale, feature windows map naturally to warehouse SQL or PySpark window operations, with the
customer snapshot table passed to pandas/scikit-learn only after aggregation. A production rollout
would add a feature store, data-contract alerts, orchestration, a model registry, calibration and
drift dashboards, and champion/challenger deployment. Spark is intentionally not included here:
1.07M lines fit comfortably on a laptop, and distributed complexity would not improve the decision.

## Data ethics, limitations, and license

Customer IDs are pseudonymous but behavioral scoring can still affect people. Use data minimisation,
access controls, retention limits, exclusion/suppression lists, auditable decision rules, and legal
review appropriate to the deployment jurisdiction. Never use this model for eligibility decisions
outside the documented retention purpose.

The dataset is [UCI Online Retail II](https://doi.org/10.24432/C5CG6D), contributed by Daqing Chen
and licensed CC BY 4.0. Source code is MIT licensed. The retailer is wholesale-heavy, the record
ends in 2011, missing customer IDs are unscorable, and observational profit estimates are sensitive
to assumed save rate and margin; external validation is required before deployment.
