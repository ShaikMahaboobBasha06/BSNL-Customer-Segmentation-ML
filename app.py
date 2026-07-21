import streamlit as st
import pandas as pd
import plotly.express as px
from predict import predict_single_customer
from utils import load_data, clean_data

st.set_page_config(page_title="BSNL Customer Intelligence", layout="wide")
st.title("📡 BSNL Customer Segmentation & Churn Dashboard")

tab1, tab2 = st.tabs(["🔮 Single Customer Prediction", "📊 Analytics"])

with tab1:
    col1, col2, col3 = st.columns(3)
    with col1:
        tenure = st.slider("Tenure (Months)", 1, 72, 24)
        monthly_charges = st.number_input("Monthly Charges (₹)", 20.0, 150.0, 70.0)
        total_charges = st.number_input("Total Charges (₹)", 20.0, 10000.0, float(tenure * monthly_charges))
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior_citizen = st.selectbox("Senior Citizen", [0, 1])

    with col2:
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

    with col3:
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No"])
        tech_support = st.selectbox("Tech Support", ["Yes", "No"])
        online_sec = st.selectbox("Online Security", ["Yes", "No"])
        online_backup = st.selectbox("Online Backup", ["Yes", "No"])
        dev_prot = st.selectbox("Device Protection", ["Yes", "No"])
        m_lines = st.selectbox("Multiple Lines", ["Yes", "No"])

    if st.button("🚀 Analyze Customer", use_container_width=True):
        input_data = {
            "Tenure_Months": tenure, "MonthlyCharges": monthly_charges, "TotalCharges": total_charges,
            "Gender": gender, "SeniorCitizen": senior_citizen, "Partner": partner, "Dependents": dependents,
            "Contract": contract, "PaymentMethod": payment_method, "InternetService": internet_service,
            "PhoneService": phone_service, "PaperlessBilling": paperless, "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_tv, "TechSupport": tech_support, "OnlineSecurity": online_sec,
            "OnlineBackup": online_backup, "DeviceProtection": dev_prot, "MultipleLines": m_lines
        }
        res = predict_single_customer(input_data)
        st.markdown("---")
        c1, c2 = st.columns(2)
        c1.metric("Churn Risk", f"{res['Churn_Probability']}%", delta="High Risk" if res['Churn_Prediction'] == "Yes" else "Low Risk", delta_color="inverse")
        c2.subheader(f"Segment: {res['Segment_Name']}")

with tab2:
    try:
        df = clean_data(load_data("dataset/BSNL_Telecom_Customer_Dataset.xlsx"))
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.pie(df, names='Churn', title='Churn Breakdown', hole=0.4), use_container_width=True)
        c2.plotly_chart(px.histogram(df, x='Contract', color='Churn', title='Churn by Contract'), use_container_width=True)
    except Exception as e:
        st.warning("Please verify dataset location.")
