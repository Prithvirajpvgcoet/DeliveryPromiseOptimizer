import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from api.main import app
from src.features import history
from src.models import optimize


def test_history_requires_completed_delivery():
    frame = pd.DataFrame(
        dict(
            purchase=pd.to_datetime(["2018-01-01", "2018-01-02", "2018-01-04"]),
            delivered=pd.to_datetime(["2018-01-04", "2018-01-03", "2018-01-07"]),
            delivery_days=[3, 1, 3],
            late=[1, 0, 0],
        )
    )
    rows = history(frame)
    assert [r[1] for r in rows] == [0, 0, 1]
    assert rows[-1][2:4] == (0, 1)


def test_policy_minimizes_within_segment():
    days = np.array([[1, 3], [1, 3]])
    actual = np.array([1, 3])
    groups = np.array(["A", "B"])
    rules = optimize(days, actual, groups, 2, 0.1)
    assert rules["A"] == 0 and rules["B"] == 1
    cost = 2 * (actual[:, None] > days) + days * 0.1
    assert (
        cost[[0, 1], [rules["A"], rules["B"]]].sum() <= cost[:, rules["global"]].sum()
    )


def test_serving():
    with TestClient(app) as client:
        assert client.get("/health").is_success
        assert client.get("/policy/SP-RJ").is_success
        payload = dict(
            seller_state="SP",
            customer_state="RJ",
            purchase="2018-05-01T15:00",
            price=100,
            freight=20,
            weight=500,
            category="health_beauty",
        )
        response = client.post("/predict-promise", json=payload)
        assert response.is_success, response.text
        data = response.json()
        assert data["p50_days"] <= data["p90_days"]
        assert 0 <= data["expected_late_probability"] <= 1
        assert (
            client.post("/predict-promise", json=dict(payload, price=-1)).status_code
            == 422
        )
