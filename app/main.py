"""FastAPI service for the breast-cancer diagnosis model.

Run locally:   uvicorn app.main:app --reload
Docs:          http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(os.getenv("MODEL_PATH", Path(__file__).resolve().parents[1] / "models" / "model.joblib"))
API_VERSION = "1.0.0"
_state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found at {MODEL_PATH}. Run `python -m src.train` first.")
    _state["bundle"] = joblib.load(MODEL_PATH)
    yield
    _state.clear()


app = FastAPI(
    title="Breast Cancer Diagnosis API",
    description="Predicts whether a breast mass is malignant or benign from 30 "
                "cell-nucleus measurements (Wisconsin Diagnostic dataset). "
                "Educational demo - not a medical device.",
    version=API_VERSION,
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    features: dict[str, float] = Field(
        ..., description="All 30 feature values keyed by name. See GET /model-info."
    )


class PredictResponse(BaseModel):
    prediction: str
    probability_malignant: float
    threshold: float
    model: str


class BatchRequest(BaseModel):
    records: list[PredictRequest] = Field(..., min_length=1, max_length=1000)


def _to_frame(records: list[dict[str, float]]) -> pd.DataFrame:
    expected = _state["bundle"]["feature_names"]
    for i, rec in enumerate(records):
        missing = set(expected) - rec.keys()
        extra = rec.keys() - set(expected)
        if missing or extra:
            raise HTTPException(
                status_code=422,
                detail={"record": i, "missing": sorted(missing), "unexpected": sorted(extra)},
            )
    return pd.DataFrame(records)[expected]


def _predict(records: list[dict[str, float]]) -> list[PredictResponse]:
    b = _state["bundle"]
    probs = b["pipeline"].predict_proba(_to_frame(records))[:, 1]
    return [
        PredictResponse(
            prediction=b["classes"][int(p >= b["threshold"])],
            probability_malignant=round(float(p), 4),
            threshold=b["threshold"],
            model=b["model_name"],
        )
        for p in probs
    ]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": "bundle" in _state, "version": API_VERSION}


@app.get("/model-info")
def model_info() -> dict:
    b = _state["bundle"]
    return {
        "model": b["model_name"],
        "threshold": b["threshold"],
        "test_metrics": b["test_metrics"],
        "feature_names": b["feature_names"],
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    return _predict([req.features])[0]


@app.post("/predict/batch", response_model=list[PredictResponse])
def predict_batch(req: BatchRequest) -> list[PredictResponse]:
    return _predict([r.features for r in req.records])
