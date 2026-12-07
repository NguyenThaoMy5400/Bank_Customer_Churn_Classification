import os
import joblib
import pandas as pd
import streamlit as st

# Configure page
st.set_page_config(page_title="Bank Customer Churn Predictor", page_icon="🏦", layout="centered")

st.title("🏦 Bank Customer Churn Predictor")
st.write("Enter customer details below to predict if they will churn (leave the bank).")


@st.cache_resource
def load_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "model", "churn_model.joblib")
    return joblib.load(model_path)


try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load model: {e}")
    model = None

# Input form
with st.form("prediction_form"):
    st.subheader("Customer Information")

    col1, col2 = st.columns(2)

    with col1:
        Geography = st.selectbox("Geography", ["France", "Spain", "Germany"])
        Gender = st.selectbox("Gender", ["Male", "Female"])
        Age = st.number_input("Age", min_value=18, max_value=100, value=30)
        Tenure = st.number_input("Tenure (Years)", min_value=0, max_value=20, value=5)
        CreditScore = st.number_input("Credit Score", min_value=300, max_value=900, value=600)

    with col2:
        Balance = st.number_input("Account Balance", min_value=0.0, value=50000.0)
        NumOfProducts = st.number_input("Number of Products", min_value=1, max_value=4, value=1)
        EstimatedSalary = st.number_input("Estimated Salary", min_value=0.0, value=60000.0)
        HasCrCard = st.selectbox("Has Credit Card?", ["Yes", "No"])
        IsActiveMember = st.selectbox("Is Active Member?", ["Yes", "No"])

    submit_button = st.form_submit_button("Predict Churn")

if submit_button:
    if model is None:
        st.error("Model is not loaded properly.")
    else:
        payload = {
            "Geography": Geography,
            "Gender": Gender,
            "HasCrCard": 1 if HasCrCard == "Yes" else 0,
            "IsActiveMember": 1 if IsActiveMember == "Yes" else 0,
            "CreditScore": float(CreditScore),
            "Age": float(Age),
            "Tenure": float(Tenure),
            "Balance": float(Balance),
            "NumOfProducts": int(NumOfProducts),
            "EstimatedSalary": float(EstimatedSalary),
        }

        with st.spinner("Calculating..."):
            df = pd.DataFrame([payload])
            prediction = model.predict(df)[0]
            probability = float(model.predict_proba(df)[0][1])

        st.markdown("---")
        st.subheader("Prediction Result")

        if bool(prediction):
            st.error(f"⚠️ **High Risk of Churn!** (Probability: {probability:.2%})")
            st.write("This customer is likely to leave the bank. Immediate retention actions are recommended.")
        else:
            st.success(f"✅ **Low Risk of Churn.** (Probability: {probability:.2%})")
            st.write("This customer is likely to stay with the bank.")

        st.progress(probability)
