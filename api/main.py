from contextlib import asynccontextmanager
from datetime import datetime, timedelta
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator, ConfigDict
from src.models import predict, Q

REGIONS = {
    s: r
    for r, states in {
        "North": "AC AM AP PA RO RR TO",
        "Northeast": "AL BA CE MA PB PE PI RN SE",
        "Southeast": "ES MG RJ SP",
        "South": "PR RS SC",
        "Central-West": "DF GO MS MT",
    }.items()
    for s in states.split()
}


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    seller_state: str
    customer_state: str
    category: str
    weight: float = Field(ge=0)
    freight: float = Field(ge=0)
    price: float = Field(gt=0)
    purchase: datetime
    prior_count: int = Field(default=0, ge=0)
    prior_late: float | None = Field(default=None, ge=0, le=1)
    prior_median: float | None = Field(default=None, ge=0)
    distance: float | None = Field(default=None, ge=0)
    volume: float | None = Field(default=None, ge=0)
    n_items: int = Field(default=1, ge=1)
    n_sellers: int = Field(default=1, ge=1)

    @field_validator("seller_state", "customer_state")
    @classmethod
    def state(cls, v):
        if v.upper() not in REGIONS:
            raise ValueError("Expected Brazilian state abbreviation")
        return v.upper()


@asynccontextmanager
async def startup(app):
    app.state.bundle = joblib.load("models/quantiles.joblib")
    yield


app = FastAPI(lifespan=startup)


@app.get("/health")
def health():
    return {"status": "ready"}


@app.get("/policy/{route}")
def policy(route: str):
    states = route.upper().split("-")
    if len(states) != 2 or any(s not in REGIONS for s in states):
        raise HTTPException(422, "Expected route such as SP-RJ")
    b = app.state.bundle
    return {
        tier: float(
            Q[b["rules"].get(REGIONS[states[1]] + "/" + tier, b["rules"]["global"])]
        )
        for tier in ["emerging", "established"]
    }


@app.post("/predict-promise")
def promise(order: Order):
    b = app.state.bundle
    ts = pd.Timestamp(order.purchase)
    f = order.model_dump()
    f.update(
        month=ts.month,
        hour=ts.hour,
        weekday=ts.weekday(),
        month_end=ts.days_in_month - ts.day,
        route=order.seller_state + "-" + order.customer_state,
        freight_ratio=order.freight / order.price,
    )
    x = pd.DataFrame([f]).replace({None: np.nan})
    days = predict(b, x)[0]
    seg = REGIONS[order.customer_state] + (
        "/established" if order.prior_count >= 50 else "/emerging"
    )
    if seg not in b["rules"]:
        seg = "global"
    n = int(np.ceil(days[b["rules"][seg]]))
    return dict(
        p50_days=days[0],
        p90_days=days[2],
        recommended_days=n,
        promise_date=(ts.date() + timedelta(days=n)).isoformat(),
        segment=seg,
        quantile=Q[b["rules"][seg]],
        expected_late_probability=b["rates"][seg],
    )
