

"""
FastAPI service for Credit Card Fraud Detection.

Endpoints:
GET  /        - API information
GET  /health  - Model health check
POST /predict - Predict fraud probability with SHAP explanations

Run from the project root:
python -m uvicorn api.main:app --reload
"""

from contextlib import asynccontextmanager
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import shap

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "fraud_detection_model.pkl"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"


# --------------------------------------------------
# 2. Model state
# --------------------------------------------------

class ModelState:
    model = None
    metadata = None
    explainer = None


state = ModelState()


# --------------------------------------------------
# 3. Load model and SHAP explainer when API starts
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model file not found: {MODEL_PATH}")

    if not METADATA_PATH.exists():
        raise RuntimeError(f"Metadata file not found: {METADATA_PATH}")

    state.model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r") as file:
        state.metadata = json.load(file)

    print("Creating SHAP explainer...")
    state.explainer = shap.TreeExplainer(state.model)

    print("Fraud detection model loaded successfully!")
    print("Model:", state.metadata["model"])
    print("Threshold:", state.metadata["threshold"])
    print("SHAP explainer loaded successfully!")

    yield

    state.model = None
    state.metadata = None
    state.explainer = None


# --------------------------------------------------
# 4. Create FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Machine Learning API for detecting potentially fraudulent transactions.",
    version="1.0.0",
    lifespan=lifespan
)


# --------------------------------------------------
# 5. Input schema
# --------------------------------------------------

class TransactionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    Time: float

    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float

    Amount: float = Field(ge=0)


# --------------------------------------------------
# 6. API routes
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Credit Card Fraud Detection API",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health")
def health():

    if state.model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded"
        )

    return {
        "status": "healthy",
        "model": state.metadata["model"],
        "n_features": len(state.metadata["features"]),
        "threshold": state.metadata["threshold"],
        "shap_enabled": state.explainer is not None
    }


@app.post("/predict")
def predict(transaction: TransactionRequest):

    if state.model is None or state.explainer is None:
        raise HTTPException(
            status_code=503,
            detail="Model or SHAP explainer is not loaded"
        )

    try:

        # Convert incoming transaction into a dictionary
        transaction_data = transaction.model_dump()

        # Arrange features in the exact training order
        feature_columns = state.metadata["features"]

        input_data = pd.DataFrame(
            [transaction_data],
            columns=feature_columns
        )

        # Predict fraud probability
        probability = float(
            state.model.predict_proba(input_data)[0][1]
        )

        # Apply the threshold selected on validation data
        threshold = float(state.metadata["threshold"])

        is_fraud = probability >= threshold

        # Calculate SHAP values
        shap_values = state.explainer.shap_values(input_data)

        # Extract SHAP contributions for fraud class (class 1)
        fraud_shap_values = np.asarray(shap_values)[0, :, 1]

        # Select five features with the largest absolute contributions
        top_indices = np.argsort(
            np.abs(fraud_shap_values)
        )[::-1][:5]

        top_features = []

        for index in top_indices:

            contribution = float(fraud_shap_values[index])

            top_features.append({
                "feature": feature_columns[index],
                "value": round(float(input_data.iloc[0, index]), 6),
                "shap_value": round(contribution, 6),
                "direction": (
                    "towards_fraud"
                    if contribution > 0
                    else "away_from_fraud"
                    if contribution < 0
                    else "no_effect"
                )
            })

        return {
            "fraud_probability": round(probability, 6),
            "is_fraud": is_fraud,
            "prediction": "FRAUD" if is_fraud else "LEGITIMATE",
            "threshold_used": threshold,
            "top_shap_features": top_features
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )
