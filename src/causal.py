import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors


def estimate(f):
    # Exclude questionnaires issued before delivery and reviews missing an outcome.
    f = f.loc[
        f.review_score.notna()
        & (f.review_date.dt.normalize() >= f.delivered.dt.normalize())
    ].copy()
    numeric = [
        "olist_days",
        "distance",
        "weight",
        "price",
        "freight",
        "prior_late",
        "prior_median",
    ]
    categorical = ["seller_state", "customer_state", "category", "month", "tier"]
    prep = ColumnTransformer(
        [
            ("n", make_pipeline(SimpleImputer(), StandardScaler()), numeric),
            (
                "c",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical,
            ),
        ]
    )
    x = prep.fit_transform(f)
    t = f.late.to_numpy()
    p = LogisticRegression(max_iter=500).fit(x, t).predict_proba(x)[:, 1]
    pd.DataFrame({"propensity": p, "late": t}).groupby(
        "late"
    ).propensity.describe().to_csv("reports/overlap.csv")
    import matplotlib.pyplot as plt

    for arm in [0, 1]:
        plt.hist(
            p[t == arm],
            bins=np.linspace(0, 1, 51),
            alpha=0.5,
            density=True,
            label=["On time", "Late"][arm],
        )
    plt.legend()
    plt.xlabel("Estimated probability of late delivery")
    plt.ylabel("Density")
    plt.savefig("reports/overlap.png")
    plt.close()
    mask = (p >= 0.025) & (p <= 0.975)
    x, t, p = x[mask], t[mask], p[mask]
    w = np.where(t == 1, 1 / p, 1 / (1 - p))

    def diff(values, weights):
        return np.average(values[t == 1], axis=0, weights=weights[t == 1]) - np.average(
            values[t == 0], axis=0, weights=weights[t == 0]
        )

    scale = np.sqrt((x[t == 1].var(0) + x[t == 0].var(0)) / 2)
    names = numeric + list(
        prep.named_transformers_["c"].get_feature_names_out(categorical)
    )
    pd.DataFrame(
        {
            "field": names,
            "raw": diff(x, np.ones(len(t))) / np.where(scale, scale, np.nan),
            "weighted": diff(x, w) / np.where(scale, scale, np.nan),
        }
    ).to_csv("reports/balance.csv", index=False)
    balance = pd.read_csv("reports/balance.csv").set_index("field")
    balance.loc[balance.weighted.abs().nlargest(15).index].plot.barh()
    plt.xlabel("Standardized mean difference")
    plt.tight_layout()
    plt.savefig("reports/balance.png")
    plt.close()
    results = []
    for outcome, y in [
        ("stars", f.review_score.to_numpy()[mask]),
        ("low_review", (f.review_score.to_numpy()[mask] <= 2).astype(float)),
    ]:
        for method, weights in [("naive", np.ones(len(t))), ("IPW", w)]:
            effect = diff(y, weights)
            influence = np.zeros(len(t))
            for arm, sign in [(1, 1), (0, -1)]:
                ix = t == arm
                influence[ix] = (
                    sign
                    * weights[ix]
                    * (y[ix] - np.average(y[ix], weights=weights[ix]))
                    / weights[ix].sum()
                )
            cluster = pd.Series(influence).groupby(f.seller_id.to_numpy()[mask]).sum()
            se = np.sqrt((cluster**2).sum())
            results.append(
                (
                    outcome,
                    method,
                    len(y),
                    effect,
                    effect - 1.96 * se,
                    effect + 1.96 * se,
                )
            )
        design = np.column_stack([np.ones(len(t)), t, x])
        coef = np.linalg.lstsq(design, y, rcond=1e-9)[0]
        loading = design @ np.linalg.pinv(design.T @ design)[:, 1]
        se = np.linalg.norm(
            pd.Series(loading * (y - design @ coef))
            .groupby(f.seller_id.to_numpy()[mask])
            .sum()
        )
        results.append(
            (outcome, "OLS", len(y), coef[1], coef[1] - 1.96 * se, coef[1] + 1.96 * se)
        )
        tight = (p >= 0.05) & (p <= 0.95)
        trimmed = np.average(
            y[tight & (t == 1)], weights=w[tight & (t == 1)]
        ) - np.average(y[tight & (t == 0)], weights=w[tight & (t == 0)])
        control = np.where(t == 0)[0]
        nearest = (
            NearestNeighbors(n_neighbors=1)
            .fit(p[control, None])
            .kneighbors(p[t == 1, None], return_distance=False)
            .ravel()
        )
        results.extend(
            [
                (outcome, "IPW tighter overlap", tight.sum(), trimmed, np.nan, np.nan),
                (
                    outcome,
                    "matched ATT",
                    sum(t),
                    np.mean(y[t == 1] - y[control[nearest]]),
                    np.nan,
                    np.nan,
                ),
            ]
        )
    out = pd.DataFrame(
        results, columns=["outcome", "method", "n", "effect", "lower", "upper"]
    )
    out.to_csv("reports/causal.csv", index=False)
    return -out.iloc[1].effect
