import streamlit as st
import requests

# Configure page
st.set_page_config(page_title="Bank Customer Churn Predictor", page_icon="🏦", layout="centered")

st.title("🏦 Bank Customer Churn Predictor")
st.write("Enter customer details below to predict if they will churn (leave the bank).")

# API URL
# We will use an environment variable or fallback to localhost
import os
API_URL = os.getenv("API_URL", "http://localhost:8000/predict")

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
    # Prepare data payload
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
        "EstimatedSalary": float(EstimatedSalary)
    }
    
    # Call FastAPI backend
    try:
        with st.spinner('Calculating...'):
            response = requests.post(API_URL, json=payload)
            
        if response.status_code == 200:
            result = response.json()
            churn = result["churn"]
            probability = result["probability"]
            
            st.markdown("---")
            st.subheader("Prediction Result")
            
            if churn:
                st.error(f"⚠️ **High Risk of Churn!** (Probability: {probability:.2%})")
                st.write("This customer is likely to leave the bank. Immediate retention actions are recommended.")
            else:
                st.success(f"✅ **Low Risk of Churn.** (Probability: {probability:.2%})")
                st.write("This customer is likely to stay with the bank.")
                
            # Progress bar for visual probability
            st.progress(probability)
            
        else:
            st.error(f"Error from API: {response.status_code}")
    except requests.exceptions.ConnectionError:
        st.error(f"Could not connect to the backend API at {API_URL}. Is it running?")
