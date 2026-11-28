import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from src.causal import estimate
import matplotlib.pyplot as plt

Q = np.array([0.5, 0.8, 0.9, 0.95])
CAT = ["category", "seller_state", "customer_state", "route"]
NUM = [
    "price",
    "freight",
    "weight",
    "volume",
    "distance",
    "prior_count",
    "prior_median",
    "prior_late",
    "hour",
    "month",
    "weekday",
    "month_end",
    "freight_ratio",
    "n_items",
    "n_sellers",
]


def encode(f, levels):
    x = f.reindex(columns=NUM + CAT).copy()
    for col in NUM:
        x[col] = pd.to_numeric(x[col], errors="raise").astype(float)
    for col in CAT:
        x[col] = pd.Categorical(
            x[col].where(x[col].isin(levels[col])), categories=levels[col]
        )
    return x


def predict(bundle, f, adjust=True):
    x = encode(f, bundle["levels"])
    forecasts = np.sort(
        np.column_stack([m.predict(x) for m in bundle["models"]]), axis=1
    )
    if adjust:
        forecasts = np.sort(forecasts + bundle["offset"], axis=1)
    return np.maximum(0, forecasts)


def optimize(days, actual, segments, loss, day_cost):
    costs = (actual[:, None] > days) * loss + days * day_cost
    rules = {}
    for seg in np.unique(segments):
        rules[seg] = int(costs[segments == seg].mean(0).argmin())
    rules["global"] = int(costs.mean(0).argmin())
    return rules


def main():
    f = pd.read_parquet("data/processed/order_features.parquet")
    f.groupby(f.purchase.dt.to_period("M")).agg(
        orders=("order_id", "size"),
        median_days=("delivery_days", "median"),
        late_rate=("late", "mean"),
    ).to_csv("reports/monthly.csv")

    def period(a, b, freeze=None):
        mask = (f.purchase >= a) & (f.purchase < b)
        if freeze:
            mask &= f.delivered < freeze
        return f[mask].copy()

    train = period("2017", "2018", "2018")
    cal = period("2018", "2018-03", "2018-03")
    val = period("2018-03", "2018-05", "2018-05")
    test = period("2018-05", "2018-07")
    loss = estimate(train[train.review_answer < "2018"])
    levels = {c: sorted(train[c].dropna().unique()) for c in CAT}
    x = encode(train, levels)

    def fit(**kwargs):
        return LGBMRegressor(
            n_estimators=160,
            num_leaves=24,
            learning_rate=0.06,
            n_jobs=4,
            verbosity=-1,
            random_state=42,
            **kwargs
        ).fit(x, train.delivery_days)

    point = fit()
    models = [fit(objective="quantile", alpha=q) for q in Q]
    b = dict(levels=levels, models=models)
    raw = predict(b, cal, False)
    residual = cal.delivery_days.to_numpy()[:, None] - raw
    b["offset"] = np.array(
        [
            np.sort(residual[:, i])[
                min(len(cal) - 1, int(np.ceil((len(cal) + 1) * q)) - 1)
            ]
            for i, q in enumerate(Q)
        ]
    )
    target = test.delivery_days.to_numpy()
    raw = predict(b, test, False)
    days = predict(b, test)
    coverage = []
    for seg, group in [("all", test), *test.groupby("segment")]:
        mask = test.index.isin(group.index)
        for i, q in enumerate(Q):
            coverage.append(
                [
                    seg,
                    len(group),
                    q,
                    (target[mask] <= raw[mask, i]).mean(),
                    (target[mask] <= days[mask, i]).mean(),
                ]
            )
    cover = pd.DataFrame(
        coverage, columns=["segment", "n", "quantile", "raw", "calibrated"]
    )
    cover.to_csv("reports/coverage.csv", index=False)
    allq = cover.iloc[:4]
    ax = allq.plot(x="quantile", y=["raw", "calibrated"], marker="o")
    ax.plot(Q, Q, "k--")
    plt.savefig("reports/calibration.png")
    plt.close()
    dval = np.ceil(predict(b, val))
    days = np.ceil(days)
    v = val.delivery_days.to_numpy()
    segments = val.segment.to_numpy()
    c = 0.05
    rules = optimize(dval, v, segments, loss, c)
    rows = []
    for seg, i in rules.items():
        m = np.ones(len(val), bool) if seg == "global" else segments == seg
        late = (v[m] > dval[m, i]).mean()
        rows.append(
            (
                seg,
                Q[i],
                dval[m, i].mean(),
                late,
                late * loss + c * dval[m, i].mean(),
                m.sum(),
            )
        )
    policy = pd.DataFrame(
        rows, columns=["segment", "quantile", "promise_days", "late_rate", "cost", "n"]
    )
    policy.to_parquet("models/policy.parquet", index=False)
    b.update(rules=rules, rates=policy.set_index("segment").late_rate.to_dict())
    joblib.dump(b, "models/quantiles.joblib")

    def recommendations(r):
        return days[np.arange(len(test)), [r.get(s, r["global"]) for s in test.segment]]

    route = train.groupby("route").delivery_days.median()
    med = train.delivery_days.median()
    fill = train[NUM].median()
    ridge = Ridge().fit(train[NUM].fillna(fill), train.delivery_days)
    joblib.dump(
        dict(point=point, ridge=ridge, fill=fill, route=route, median=med),
        "models/baselines.joblib",
    )
    predictions = {
        "Olist": test.olist_days,
        "Median": np.full(len(test), med),
        "Route": test.route.map(route).fillna(med),
        "Ridge": ridge.predict(test[NUM].fillna(fill)),
        "LightGBM": point.predict(encode(test, levels)),
    }
    metrics = []
    for name, p in predictions.items():
        positive = target > 0
        metrics.append(
            [
                name,
                mean_absolute_error(target, p),
                mean_squared_error(target, p) ** 0.5,
                np.mean(
                    abs(target[positive] - np.asarray(p)[positive]) / target[positive]
                ),
                np.mean(target > np.ceil(p)),
            ]
        )
    pd.DataFrame(
        metrics, columns=["model", "mae", "rmse", "mape_positive", "late_rate"]
    ).to_csv("reports/baselines.csv", index=False)
    shap = point.booster_.predict(encode(test.iloc[:2000], levels), pred_contrib=True)
    pd.Series(abs(shap[:, :-1]).mean(0), index=x.columns).sort_values().tail(
        12
    ).plot.barh(xlabel="Mean absolute SHAP contribution (days)")
    plt.tight_layout()
    plt.savefig("reports/drivers.png")
    plt.close()
    test.assign(abs_error=abs(target - predictions["LightGBM"])).groupby(
        ["customer_state", "category"], dropna=False
    ).abs_error.agg(["mean", "size"]).to_csv("reports/errors.csv")
    replay = {
        "Olist": test.olist_days.to_numpy(),
        "Train mean": np.full(len(test), np.ceil(train.delivery_days.mean())),
        "Global P90": days[:, 2],
        "Segment": recommendations(rules),
    }
    sim = []
    for name, p in replay.items():
        late = target > p
        cost = loss * late + c * p
        savings = loss * (target > replay["Olist"]) + c * replay["Olist"] - cost
        rng = np.random.default_rng(42)
        interval = np.quantile(
            [rng.choice(savings, len(savings)).mean() for _ in range(500)],
            [0.025, 0.975],
        )
        sim.append(
            [
                name,
                len(p),
                p.mean(),
                late.mean(),
                cost.sum(),
                cost.mean(),
                -loss * (late.mean() - test.late.mean()),
                savings.mean(),
                *interval,
            ]
        )
    pd.DataFrame(
        sim,
        columns=[
            "policy",
            "n",
            "days",
            "late_rate",
            "total_cost",
            "avg_cost",
            "review_delta",
            "savings",
            "lower",
            "upper",
        ],
    ).to_csv("reports/simulated.csv", index=False)
    sweep = []
    for l in [0.25, 0.5, 1, 2, 4]:
        for cc in [0.01, 0.025, 0.05, 0.1, 0.2]:
            p = recommendations(optimize(dval, v, segments, l, cc))
            sweep.append(
                (
                    l,
                    cc,
                    np.mean(
                        l * ((target > replay["Olist"]).astype(float) - (target > p))
                        + cc * (replay["Olist"] - p)
                    ),
                )
            )
    heat = pd.DataFrame(sweep, columns=["loss", "day_cost", "simulated_savings"]).pivot(
        index="loss", columns="day_cost", values="simulated_savings"
    )
    heat.to_csv("reports/sensitivity.csv")
    plt.imshow(heat, aspect="auto")
    plt.xticks(range(5), heat.columns)
    plt.yticks(range(5), heat.index)
    plt.xlabel("Cost per promised day")
    plt.ylabel("Late penalty")
    plt.colorbar(label="Simulated savings vs Olist")
    plt.tight_layout()
    plt.savefig("reports/sensitivity.png")


if __name__ == "__main__":
    main()
