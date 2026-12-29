"""Interactive Streamlit client for the Flask prediction service."""
import os

import requests
import streamlit as st

st.set_page_config(page_title="Voyage Analytics", page_icon="✈")
st.title("Voyage Analytics")
st.write("Estimate a flight price using the deployed regression model.")
with st.form("flight"):
    origin = st.text_input("Origin", "Recife (PE)")
    destination = st.text_input("Destination", "Florianopolis (SC)")
    flight_type = st.selectbox("Flight type", ["economic", "premium", "firstClass"])
    agency = st.text_input("Agency", "CloudFy")
    time = st.number_input("Flight time (hours)", min_value=0.01, value=2.0)
    distance = st.number_input("Distance (km)", min_value=0.01, value=700.0)
    submitted = st.form_submit_button("Estimate price")
if submitted:
    payload = {"from": origin, "to": destination, "flightType": flight_type,
               "agency": agency, "time": time, "distance": distance}
    try:
        response = requests.post(os.getenv("VOYAGE_API_URL", "http://localhost:5000") + "/predict",
                                 json=payload, timeout=15)
        response.raise_for_status()
        st.metric("Estimated price", f"{response.json()['predicted_price']:,.2f}")
    except requests.RequestException as exc:
        st.error(f"Prediction service unavailable or input rejected: {exc}")
