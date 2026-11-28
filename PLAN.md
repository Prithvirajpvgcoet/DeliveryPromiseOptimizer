# Delivery Promise Optimizer implementation plan

| Day | Build | Acceptance gate |
|---|---|---|
| 1 | Validate nine source files, reconcile database loads, collapse geography, items and reviews | Unique order grain, documented exclusions |
| 2 | Compute checkout features and seller history, profile monthly cohorts | Every historical label was delivered before checkout |
| 3 | Chronological baselines and LightGBM | Score identical final orders and record segment error |
| 4 | Train four quantiles and calibrate on a later disjoint slice | Report held-out coverage before and after correction |
| 5 | Estimate reviewed-order lateness effect with regression and propensity weighting | Report intervals, overlap, balance and sensitivity |
| 6 | Choose a trained quantile for each customer region and seller tier | Freeze decisions on validation data with a global fallback |
| 7 | Replay four policies and vary economic assumptions | Paired uncertainty intervals and simulated impact table |
| 8 | Package API, dashboard, memo, CI and deployment | Reproduce locally, exercise endpoint and verify public URLs after deployment |

Use calendar dates for the customer-facing deadline. Train only on labels observed before each evaluation boundary. Reserve January–February 2018 for calibration, March–April for policy selection and May–June for final evaluation. July onward supplies follow-up. Use four directly estimated quantiles to avoid unsupported tail extrapolation. Treat conversion and review-star values as scenario parameters. Interpret results conditional on observed delivery and, for review analysis, review availability.
