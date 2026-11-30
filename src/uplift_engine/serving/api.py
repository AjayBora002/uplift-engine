import os
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from uplift_engine.serving.schemas import CustomerFeatures, UpliftResponse

MODEL_PATH = os.environ.get("MODEL_PATH", "artifacts/models/latest/model.joblib")
UPLIFT_THRESHOLD = float(os.environ.get("UPLIFT_THRESHOLD", "0.0"))
MODEL_VERSION = os.environ.get("MODEL_VERSION", "v1")

app = FastAPI(
    title="Causal Uplift Engine",
    description="Estimates incremental campaign impact and recommends targeting actions.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None


def get_model():
    global model

    if model is None:
        if not Path(MODEL_PATH).exists():
            raise HTTPException(
                status_code=503,
                detail="Model artifact not found. Train a model first.",
            )

        model = joblib.load(MODEL_PATH)

    return model


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
    }


@app.post("/predict", response_model=UpliftResponse)
def predict(customer: CustomerFeatures):
    uplift_model = get_model()

    features = np.array(
        [[
            customer.f0,
            customer.f1,
            customer.f2,
            customer.f3,
            customer.f4,
            customer.f5,
            customer.f6,
            customer.f7,
            customer.f8,
            customer.f9,
            customer.f10,
        ]],
        dtype="float32",
    )

    try:
        predicted_uplift = float(uplift_model.predict_uplift(features)[0])
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {error}",
        )

    recommended_action = (
        "contact"
        if predicted_uplift >= UPLIFT_THRESHOLD
        else "do_not_contact"
    )

    return UpliftResponse(
        predicted_uplift=predicted_uplift,
        recommended_action=recommended_action,
        model_version=MODEL_VERSION,
        policy_threshold=UPLIFT_THRESHOLD,
    )