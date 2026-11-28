from pathlib import Path
import subprocess
import pandas as pd
import numpy as np
from bisect import insort

FILES = dict(
    orders="orders",
    items="order_items",
    reviews="order_reviews",
    customers="customers",
    sellers="sellers",
    geo="geolocation",
    products="products",
    payments="order_payments",
    translation="translation",
)


def path(key):
    name = (
        "product_category_name_translation.csv"
        if key == "translation"
        else f"olist_{FILES[key]}_dataset.csv"
    )
    return next(
        (p for p in [Path("data/raw") / name, Path("data") / name] if p.exists()),
        Path("data/raw") / name,
    )


def download():
    if not all(path(k).exists() for k in FILES):
        subprocess.run(
            [
                "kaggle",
                "datasets",
                "download",
                "-d",
                "olistbr/brazilian-ecommerce",
                "-p",
                "data/raw",
                "--unzip",
            ],
            check=True,
        )
    for key in FILES:
        if not path(key).is_file():
            raise FileNotFoundError(path(key))


def history(group):
    finished = sorted(
        zip(group.delivered, group.delivery_days, group.late, strict=True)
    )
    i = late = 0
    durations = []
    rows = []
    for row in group.sort_values("purchase").itertuples():
        while i < len(finished) and finished[i][0] < row.purchase:
            _, days, flag = finished[i]
            insort(durations, days)
            late += flag
            i += 1
        median = (durations[(i - 1) // 2] + durations[i // 2]) / 2 if i else np.nan
        rows.append(
            (
                row.Index,
                i,
                late / i if i else np.nan,
                median,
                finished[i - 1][0] if i else pd.NaT,
            )
        )
    return rows


def build(postgres=False):
    import sqlite3

    db = sqlite3.connect(":memory:")
    quality = []
    for key in FILES:
        frame = pd.read_csv(path(key))
        ids = {
            "orders": ["order_id"],
            "items": ["order_id", "order_item_id"],
            "customers": ["customer_id"],
            "products": ["product_id"],
            "sellers": ["seller_id"],
            "payments": ["order_id", "payment_sequential"],
            "translation": ["product_category_name"],
        }
        if key in ids and frame.duplicated(ids[key]).any():
            raise ValueError(f"Duplicate key in {key}")
        for col in frame.filter(regex=r"(_timestamp|_date|_at)$"):
            pd.to_datetime(frame[col].dropna(), format="mixed", errors="raise")
        frame.to_sql(key, db, index=False)
        count = db.execute(f"select count(*) from {key}").fetchone()[0]
        assert count == len(frame)
        quality.append(
            f"## {key} ({count:,} rows)\n\nExact duplicate rows {frame.duplicated().sum()}.\n\nMissing fraction by field\n\n"
            + frame.isna().mean().round(4).to_string()
        )
    Path("reports/data_quality_report.md").write_text("\n\n".join(quality))
    if postgres:
        from src.postgres import extract

        f = extract()
    else:
        f = pd.read_sql_query(Path("sql/03_features.sql").read_text(), db)
    db.close()
    for col in ["purchase", "delivered", "estimate", "review_date", "review_answer"]:
        f[col] = pd.to_datetime(f[col], format="mixed")
    assert f.order_id.is_unique
    f["delivery_days"] = (
        f.delivered.dt.normalize() - f.purchase.dt.normalize()
    ).dt.days
    f["olist_days"] = (f.estimate.dt.normalize() - f.purchase.dt.normalize()).dt.days
    f = f.loc[(f.delivery_days >= 0) & (f.olist_days >= 0)].copy()
    f["late"] = f.delivery_days.gt(f.olist_days).astype(int)
    lat, lon, lat2, lon2 = [np.radians(f[c]) for c in ("slat", "slng", "clat", "clng")]
    f["distance"] = 12742 * np.arcsin(
        np.sqrt(
            np.clip(
                np.sin((lat2 - lat) / 2) ** 2
                + np.cos(lat) * np.cos(lat2) * np.sin((lon2 - lon) / 2) ** 2,
                0,
                1,
            )
        )
    )
    rows = [r for _, g in f.groupby("seller_id") for r in history(g)]
    f = f.join(
        pd.DataFrame(
            rows,
            columns=[
                "idx",
                "prior_count",
                "prior_late",
                "prior_median",
                "latest_history",
            ],
        ).set_index("idx")
    )
    assert (
        f.latest_history.dropna() < f.loc[f.latest_history.notna(), "purchase"]
    ).all()
    for key, values in dict(
        month=f.purchase.dt.month,
        hour=f.purchase.dt.hour,
        weekday=f.purchase.dt.weekday,
        month_end=f.purchase.dt.days_in_month - f.purchase.dt.day,
    ).items():
        f[key] = values
    f["route"] = f.seller_state + "-" + f.customer_state
    f["freight_ratio"] = f.freight / f.price.replace(0, np.nan)
    f["tier"] = np.where(f.prior_count >= 50, "established", "emerging")
    regions = {
        "North": "AC AM AP PA RO RR TO",
        "Northeast": "AL BA CE MA PB PE PI RN SE",
        "Southeast": "ES MG RJ SP",
        "South": "PR RS SC",
        "Central-West": "DF GO MS MT",
    }
    f["region"] = f.customer_state.map(
        {s: r for r, states in regions.items() for s in states.split()}
    )
    f["segment"] = f.region + "/" + f.tier
    Path("data/processed").mkdir(exist_ok=True, parents=True)
    f.to_parquet("data/processed/order_features.parquet", index=False)


if __name__ == "__main__":
    import sys

    build("--postgres" in sys.argv)
