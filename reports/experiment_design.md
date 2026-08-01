# Retention A/B Test Design

## Decision and hypothesis

Targeted retention outreach increases 60-day repeat purchase without destroying margin.

- **Eligible population:** Customers selected by the locked risk × value policy at scoring time.
- **Treatment:** Policy-assigned outreach and offer.
- **Control:** Business-as-usual communication; no campaign-specific offer.
- **Randomisation:** 1:1 customer-level randomisation, stratified by persona and risk decile.

## Power and duration

The fixed-horizon design uses alpha=0.05, power=0.8, a baseline
purchase rate of 31.0%, and an absolute minimum detectable
effect of 4.0%.

- Sample per arm: **2,169**
- Total sample: **4,338**
- Expected duration: **9 weeks**

## Metrics and analysis

Primary metric: **60-day repeat-purchase rate (intention-to-treat).**

Secondary and guardrail metrics:

- 90-day contribution margin per eligible customer
- 90-day revenue
- unsubscribe rate
- discount cost

Analysis: Two-proportion z-test plus covariate-adjusted logistic regression; report risk difference and 95% CI.

Success: Primary metric improves at two-sided p<0.05 and incremental contribution margin is positive.

## Threats to validity

- Cross-device identity contamination
- Concurrent marketing campaigns
- Offer spillover between customers
- Seasonality during the 60-day outcome window
- Non-compliance with assigned outreach
- Repeated testing before the fixed horizon closes
