import streamlit as st

from src.churn.model import load_artifact, predict_label, predict_probability
from src.churn.schema import CONTRACTS, INTERNET_SERVICES, PAYMENT_METHODS, YES_NO
from src.churn.train import MODEL_PATH


st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon=":chart_with_downwards_trend:",
    layout="centered",
)

st.title("Customer Churn Predictor")

if not MODEL_PATH.exists():
    st.warning("Model not found. Run `python -m src.churn.train` first.")
    st.stop()

artifact = load_artifact(MODEL_PATH)

with st.form("customer_form"):
    tenure = st.slider("Tenure in months", 0, 72, 12)
    monthly_charges = st.number_input("Monthly charges", min_value=0.0, value=79.9)
    total_charges = st.number_input(
        "Total charges", min_value=0.0, value=float(tenure) * monthly_charges
    )
    contract = st.selectbox("Contract", CONTRACTS)
    internet_service = st.selectbox("Internet service", INTERNET_SERVICES)
    payment_method = st.selectbox("Payment method", PAYMENT_METHODS)
    online_security = st.selectbox("Online security", YES_NO)
    tech_support = st.selectbox("Tech support", YES_NO)
    senior_citizen = st.toggle("Senior citizen")
    paperless_billing = st.selectbox("Paperless billing", YES_NO)
    submitted = st.form_submit_button("Predict churn")

if submitted:
    row = {
        "tenure": tenure,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "contract": contract,
        "internet_service": internet_service,
        "payment_method": payment_method,
        "online_security": online_security,
        "tech_support": tech_support,
        "senior_citizen": int(senior_citizen),
        "paperless_billing": paperless_billing,
    }
    probability = predict_probability(row, artifact)
    label = predict_label(row, artifact, artifact.get("threshold", 0.5))

    st.metric("Churn prediction", label)
    st.progress(probability)
    st.write(f"Estimated churn probability: **{probability:.1%}**")
