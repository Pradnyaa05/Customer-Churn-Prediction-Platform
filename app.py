from fastapi import FastAPI, HTTPException
from predict import predict_customer
from pydantic import BaseModel
import joblib
import pandas as pd
import json
import os

# ==========================================
# FASTAPI APP
# ==========================================

app = FastAPI(
    title="Intelligent Customer Churn Prediction API",
    description="Predict Customer Churn using Machine Learning",
    version="1.0"
)

# ==========================================
# LOAD TRAINED PIPELINE
# ==========================================

MODEL_PATH = "models/churn_pipeline.pkl"
METRICS_PATH = "outputs/metrics.json"
MODEL_INFO_PATH = "outputs/model_info.json"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Model not found! Please run train.py first."
    )

pipeline = joblib.load(MODEL_PATH)

# ==========================================
# INPUT SCHEMA
# ==========================================

class CustomerData(BaseModel):

    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

# ==========================================
# HOME
# ==========================================

@app.get("/")
def home():
    return {
        "message": "Customer Churn Prediction API is Running!",
        "docs": "/docs"
    }

# ==========================================
# MODEL INFO
# ==========================================

@app.get("/model-info")
def model_info():

    if not os.path.exists(MODEL_INFO_PATH):
        raise HTTPException(
            status_code=404,
            detail="model_info.json not found"
        )

    with open(MODEL_INFO_PATH, "r") as f:
        return json.load(f)

# ==========================================
# METRICS
# ==========================================

@app.get("/metrics")
def metrics():

    if not os.path.exists(METRICS_PATH):
        raise HTTPException(
            status_code=404,
            detail="metrics.json not found"
        )

    with open(METRICS_PATH, "r") as f:
        return json.load(f)
    
import subprocess

# ==========================================
# PREDICT
# ==========================================

@app.post("/predict")
def predict(customer: CustomerData):

    try:

        result = predict_customer(customer.dict())

        return result

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

# ==========================================
# TRAIN MODEL AGAIN
# ==========================================

@app.post("/train")
def train_model():

    try:

        result = subprocess.run(
            ["python", "train.py"],
            capture_output=True,
            text=True
        )

        if result.returncode != 0:

            raise HTTPException(
                status_code=500,
                detail=result.stderr
            )

        global pipeline

        pipeline = joblib.load(
            "models/churn_pipeline.pkl"
        )

        return {
            "message": "Model Trained Successfully",
            "output": result.stdout
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health")
def health():

    return {
        "status": "Healthy",
        "model_loaded": True
    }

# ==========================================
# START MESSAGE
# ==========================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )