from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from fraud_detection.pipelines.prediction import load_model_bundle, predict_frame

ARTIFACT = Path("artifacts/model.joblib")
app = FastAPI(title="Fraud Detection API", version="0.2.0")
_model = None
_metadata = None


class PredictionRequest(BaseModel):
    records: list[dict]


@app.on_event("startup")
def load_artifact():
    global _model, _metadata
    if ARTIFACT.exists():
        _model, _metadata = load_model_bundle(ARTIFACT)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.post("/predict")
def predict(request: PredictionRequest):
    if _model is None or _metadata is None:
        raise HTTPException(status_code=503, detail="Model artifact is not loaded.")
    try:
        frame = pd.DataFrame(request.records)
        output = predict_frame(frame, _model, _metadata, _metadata.get("target", "is_fraud"))
        return {"predictions": output.to_dict(orient="records")}
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
