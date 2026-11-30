import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Causal Uplift Engine",
    layout="wide",
)

st.title("Causal Uplift Engine")
st.write(
    "Estimate which customers a campaign actually influences — and what that "
    "is worth under your campaign budget."
)

st.sidebar.header("Campaign economics")

budget = st.sidebar.number_input(
    "Campaign budget",
    min_value=0.0,
    value=100000.0,
    step=1000.0,
)

cost_per_contact = st.sidebar.number_input(
    "Cost per contact",
    min_value=0.0,
    value=2.0,
    step=0.1,
)

profit_per_conversion = st.sidebar.number_input(
    "Profit per conversion",
    min_value=0.0,
    value=40.0,
    step=1.0,
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Budget", f"${budget:,.0f}")

with col2:
    st.metric("Cost per contact", f"${cost_per_contact:,.2f}")

with col3:
    st.metric("Profit per conversion", f"${profit_per_conversion:,.2f}")

st.header("Customer uplift scoring")

st.write(
    "Enter customer features below to obtain an uplift score and recommended action."
)

customer_features = {}

for feature_index in range(11):
    customer_features[f"f{feature_index}"] = st.number_input(
        f"Feature f{feature_index}",
        value=0.0,
    )

if st.button("Get uplift score"):
    try:
        response = requests.post(
            f"{API_URL}/predict",
            json=customer_features,
            timeout=10,
        )

        if response.status_code != 200:
            st.error(f"API error: {response.text}")
        else:
            result = response.json()

            st.metric(
                "Predicted uplift",
                f"{result['predicted_uplift']:.4f}",
            )

            st.write(
                f"Recommended action: **{result['recommended_action']}**"
            )

    except Exception as error:
        st.error(f"Could not connect to API: {error}")