import os
import requests
import pandas as pd
import streamlit as st

st.title("Delivery Promise Optimizer")
calc, sim, evidence = st.tabs(
    ["Promise calculator", "Simulated policies", "Review impact"]
)
with calc:
    with st.form("checkout"):
        seller = st.text_input("Seller state", "SP")
        customer = st.text_input("Customer state", "RJ")
        category = st.text_input("English product category", "health_beauty")
        weight = st.number_input("Basket weight (g)", min_value=0.0, value=500.0)
        price = st.number_input("Basket price (BRL)", min_value=0.01, value=100.0)
        freight = st.number_input("Freight (BRL)", min_value=0.0, value=20.0)
        count = st.number_input(
            "Previously delivered seller orders", min_value=0, value=0
        )
        day = st.date_input("Purchase date")
        hour = st.time_input("Purchase time")
        submit = st.form_submit_button("Calculate promise")
    if submit:
        try:
            response = requests.post(
                os.getenv("API_URL", "http://localhost:8000") + "/predict-promise",
                json=dict(
                    seller_state=seller,
                    customer_state=customer,
                    category=category,
                    weight=weight,
                    price=price,
                    freight=freight,
                    prior_count=count,
                    purchase=f"{day}T{hour}",
                ),
                timeout=30,
            )
            response.raise_for_status()
            st.json(response.json())
            st.caption(
                "Late probability is the validation average for this region and seller tier."
            )
        except requests.RequestException as exc:
            st.error(str(exc))
with sim:
    table = pd.read_csv("reports/simulated.csv").set_index("policy")
    st.bar_chart(table.late_rate)
    st.dataframe(table)
with evidence:
    st.dataframe(pd.read_csv("reports/causal.csv"))
    st.image("reports/sensitivity.png")
    st.caption(
        "Simulated savings depend on assumed costs. Review estimates apply to reviewed orders in the propensity overlap sample."
    )
