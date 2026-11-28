# Delivery Promise Optimizer
Link: https://prithvirajpvgcoet-deliverypromiseoptimizer-appdashboard-tmswv9.streamlit.app/

Choose the date to show at checkout. Shorter promises may improve conversion, while broken promises can cost customer trust. This project estimates delivery quantiles and the review penalty associated with lateness, then replays alternative dates on historical orders.

[Implementation plan](PLAN.md) | [Decision memo](memo/memo.md) | [Local dashboard](http://localhost:8501) | [Interactive API](http://localhost:8000/docs)

## Held-out results

The feature table contains 96,470 delivered orders from nine Olist CSVs. The final test covers 12,845 purchases in May and June 2018.

| Policy | Mean promised days | Simulated late rate | Simulated cost / order |
|---|---:|---:|---:|
| Olist estimate | 25.84 | 4.00% | 1.314 |
| Training mean | 13.00 | 24.13% | 0.783 |
| Order-specific P90 | 19.24 | 6.38% | 0.997 |
| Region and seller-tier optimum | 11.12 | 27.88% | 0.709 |

Cost equals late probability times 0.549 units plus promised days times 0.05 units. One lost review star is assumed to cost one unit. The simulated saving for the optimum is 0.605 units/order (paired order bootstrap interval 0.599-0.613). This interval holds fitted models and economic assumptions fixed. For the fixed P50 policy, the advantage over Olist disappears when the penalty per late order exceeds about 62 times the daily cost. See the [sensitivity sweep](reports/sensitivity.png) for policies reselected at each cost ratio.

The route median achieved 4.39 days MAE versus 4.58 for point LightGBM. LightGBM had lower RMSE (6.44 versus 6.50). Route, prior seller delivery time and distance had the largest mean absolute SHAP contributions. [Benchmark table](reports/baselines.csv) | [Driver plot](reports/drivers.png)

| Quantile | Raw coverage | Adjusted coverage |
|---|---:|---:|
| P50 | 62.7% | 66.4% |
| P80 | 81.8% | 86.5% |
| P90 | 88.9% | 92.2% |
| P95 | 94.2% | 95.5% |

Coverage uses continuous forecasts. Checkout rounds up to whole calendar days, which increases coverage further. P50 and P80 miss the calibration target materially. The order-specific P90 pilot in the memo includes a regional coverage check. [Calibration by segment](reports/coverage.csv)

## Architecture

```mermaid
flowchart LR
    CSV[Olist CSVs] --> DB[PostgreSQL or local SQLite]
    DB --> SQL[Order-grain SQL]
    SQL --> F[Point-in-time features in Parquet]
    F --> Q[LightGBM and calibration]
    F --> C[Review effect estimation]
    Q --> P[Validation policy selection]
    C --> P
    P --> R[Held-out replay and memo]
    P --> API[FastAPI]
    API --> UI[Streamlit]
```

The highest-priced item determines primary seller and category. Geography is averaged per ZIP prefix. Seller history uses deliveries completed strictly before the order. Calendar features use local checkout time. Review scores and actual delivery events enter labels and evaluation only. The training cohort begins in January 2017 after sparse early months. January-February 2018 calibrates four fitted quantiles, March-April selects the cheapest candidate per region and tier, and May-June supplies the final test. Training, calibration and selection use deliveries observed before the next boundary. This can underrepresent slow deliveries near each boundary. Discrete day labels and temporal drift limit calibration.

## Reproduction

From the repository root, install the pinned dependencies into an active virtual environment with Python 3.12 or newer. Supply Kaggle credentials for the download or place all nine original CSVs in data/raw or data. The tested Windows run used Python 3.14 and SQLite. Docker uses Python 3.12.

```sh
python -m pip install -r requirements.txt
make download
make features
make train
make serve
```

The Makefile uses Docker Compose PostgreSQL 16 on localhost port 55432 for the database path. Set DATABASE_URL if using a different PostgreSQL password or host. The loader replaces tables in its dedicated promise_olist schema inside one transaction. To reproduce without Make or Docker use the following commands. Run the last two in separate terminals.

```sh
python -m src.download
python -m src.features
python -m src.models
python -m pytest -q
python -m uvicorn api.main:app --port 8000
python -m streamlit run app/dashboard.py
```

Open the local dashboard at port 8501. The API loads the trained artifact at startup. Missing seller history defaults to an emerging seller, and optional missing measurements use the tree model's missing-value handling. Late probability is the segment validation rate. The calculator returns the unconstrained cost optimizer's recommendation. The memo proposes a separate, service-conscious pilot.

## Causal interpretation

OLS, propensity weighting and nearest-neighbor matching use pre-delivery controls including original promise length. The reviewed sample excludes questionnaires issued before the delivery day. Effects apply to this selected overlap population under conditional exchangeability. Maximum absolute weighted standardized difference is 0.154, above the 0.10 goal. Confidence intervals cluster by primary seller and condition on fitted propensity weights. The narrower propensity window moves the weighted effect from -0.55 to -0.33 stars. Under a simple additive binary-confounder model, an omitted factor with a one-star outcome effect would need a 55-percentage-point prevalence gap after weighting to explain the headline estimate. The analysis uses the plan's OLS/IPW fallback. [Effect table](reports/causal.csv) | [Balance](reports/balance.png) | [Overlap](reports/overlap.png)

## Portfolio summary

- Built and evaluated four LightGBM delivery quantiles on 96,470 delivered Olist orders. Adjusted P90 achieved 92.2% held-out coverage.
- Estimated a 0.55-star observational lateness penalty with propensity weighting and quantified how changing the overlap population affected the estimate.
- Built a FastAPI and Streamlit checkout tool and replayed four policies. The P90 scenario shortened the average promise by 6.6 days with a 2.4-percentage-point increase in simulated lateness.

The repository includes trained models, aggregate reports and a CI workflow. Local verification covers feature extraction, training, API prediction and dashboard rendering. PostgreSQL runtime, hosted CI and public deployment require verification in the target environment.
