from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from typing import List
from src.config import ARTIFACTS, INPUT_COLUMNS
from src.validation import validate_frame

app = FastAPI(title="SET 07 Network Latency Breach API", version="1.0.0")
MODEL_PATH = ARTIFACTS / "network_latency_pipeline.joblib"

class NetworkRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    concurrent_sessions: int = Field(ge=20, le=1000)
    uplink_utilization: float = Field(ge=10, le=100)
    available_capacity: float
    packet_loss: float
    background_traffic: float = Field(ge=0, le=300)
    access_point_load: float = Field(ge=10, le=100)
    redundancy_available: int = Field(ge=0, le=1)
    exam_session: int = Field(ge=0, le=1)

def load_model():
    if not MODEL_PATH.exists():
        raise RuntimeError("Model artifact not found. Run python generate_data.py and python train.py first.")
    return joblib.load(MODEL_PATH)

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": MODEL_PATH.exists()}

@app.post("/predict")
def predict(records: List[NetworkRecord]):
    if not records:
        raise HTTPException(status_code=400, detail="At least one record is required")
    frame = pd.DataFrame([r.model_dump() for r in records], columns=INPUT_COLUMNS)
    try:
        validate_frame(frame)
        model = load_model()
        probabilities = model.predict_proba(frame)[:, 1]
        classes = model.predict(frame)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {"predictions": [
        {"prediction": int(label),
         "risk_probability": round(float(prob), 4),
         "status": "Latency Breach Risk" if int(label) == 1 else "Network Stable"}
        for label, prob in zip(classes, probabilities)
    ]}
