from fastapi import FastAPI
import joblib
import pandas as pd
import os

from schemas import CustomerData

app = FastAPI(title="Bank Customer Churn API")

# Load model
# Note: since the backend will be containerized, we will COPY the model inside the container
# For local testing, we fallback to ../model/churn_model.joblib
model_path = os.getenv("MODEL_PATH", "../model/churn_model.joblib")
try:
    model = joblib.load(model_path)
except Exception as e:
    print(f"Could not load model at {model_path}. Error: {e}")
    model = None

@app.get("/")
def read_root():
    return {"message": "Bank Customer Churn API is running!"}

@app.post("/predict")
def predict_churn(data: CustomerData):
    if model is None:
        return {"error": "Model not loaded properly"}
        
    # Convert input data to DataFrame
    df = pd.DataFrame([data.dict()])
    
    # Predict
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]
    
    return {
        "churn": bool(prediction),
        "probability": float(probability)
    }
