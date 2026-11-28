"""PostgreSQL staging and extraction in one transaction."""

import os
from pathlib import Path
import psycopg
import pandas as pd
from src.features import FILES, path


def extract():
    with psycopg.connect(
        os.getenv(
            "DATABASE_URL", "postgresql://postgres:olist_local@localhost:55432/olist"
        )
    ) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE SCHEMA IF NOT EXISTS promise_olist")
            cur.execute("SET LOCAL search_path TO promise_olist")
            cur.execute(Path("sql/01_schema.sql").read_text())
            cur.execute("TRUNCATE " + ", ".join(FILES))
            for key in FILES:
                with path(key).open("rb") as src, cur.copy(
                    f"COPY {key} FROM STDIN WITH (FORMAT CSV, HEADER TRUE)"
                ) as sink:
                    while chunk := src.read(1024 * 1024):
                        sink.write(chunk)
                cur.execute(f"SELECT count(*) FROM {key}")
                if cur.fetchone()[0] != len(pd.read_csv(path(key), usecols=[0])):
                    raise ValueError(key)
            cur.execute(Path("sql/03_features.sql").read_text())
            return pd.DataFrame.from_records(
                cur.fetchall(),
                columns=[c.name for c in cur.description],
                coerce_float=True,
            )
