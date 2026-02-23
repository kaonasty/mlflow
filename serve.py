"""
serve.py — FastAPI Model Serving Endpoint

Loads the MLflow iris-classifier model at startup and exposes:
  GET  /health      — liveness probe
  GET  /model-info  — metadata about the loaded model
  POST /predict     — accepts Iris features, returns prediction

Environment Variables:
  MLFLOW_TRACKING_URI  — MLflow backend store (default: sqlite:///mlflow.db)
  MODEL_NAME           — Registered model name (default: iris-classifier)
  MODEL_STAGE          — Registry stage to load (default: Production)
  MODEL_RUN_ID         — If set, load directly by run ID (bypasses registry)
  ENV_NAME             — Human-readable environment label
"""

import os
import time
import glob
from contextlib import asynccontextmanager
from typing import Optional

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MODEL_NAME   = os.getenv("MODEL_NAME", "iris-classifier")
MODEL_STAGE  = os.getenv("MODEL_STAGE", "Production")
MODEL_RUN_ID = os.getenv("MODEL_RUN_ID", "")          # optional override
ENV_NAME     = os.getenv("ENV_NAME", "production")

IRIS_FEATURE_NAMES = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]
IRIS_TARGET_NAMES = ["setosa", "versicolor", "virginica"]

# ─────────────────────────────────────────────
# Global model state
# ─────────────────────────────────────────────
_model      = None
_model_uri  = ""
_loaded_at  = 0.0


def _find_model_uri_from_disk() -> str:
    """
    Fallback: scan mlruns/ on disk to find the latest model artifact folder.
    This works even when the registry database stores host-absolute paths
    that are invalid inside a Docker container (e.g. Windows paths in Linux).
    Returns a local directory path loadable by mlflow.sklearn.load_model().

    MLflow stores registered model artifacts at:
      mlruns/<experiment_id>/models/m-<uuid>/artifacts/MLmodel
    """
    # Try the registered-model layout first (MLflow >= 2.x default for registry)
    patterns = [
        os.path.join("mlruns", "*", "models", "*", "artifacts", "MLmodel"),
        # Fallback: old per-run layout
        os.path.join("mlruns", "*", "*", "artifacts", "model", "MLmodel"),
        # Generic catch-all
        os.path.join("mlruns", "**", "MLmodel"),
    ]

    candidates = []
    for pat in patterns:
        found = glob.glob(pat, recursive=True)
        candidates.extend(found)

    if not candidates:
        raise FileNotFoundError(
            "No MLmodel files found under mlruns/. "
            "Run train.py first and ensure mlruns/ is present in the container."
        )

    # Use most recently modified
    candidates.sort(key=lambda p: os.path.getmtime(p))
    model_dir = os.path.dirname(candidates[-1])   # strip /MLmodel filename
    return model_dir


def load_model() -> None:
    global _model, _model_uri, _loaded_at

    mlflow.set_tracking_uri(TRACKING_URI)

    # ── Strategy 1: explicit run ID override ──────────────────
    if MODEL_RUN_ID:
        _model_uri = f"runs:/{MODEL_RUN_ID}/model"
        print(f"[serve] Loading by run ID: {_model_uri}")
        try:
            _model = mlflow.sklearn.load_model(_model_uri)
            _loaded_at = time.time()
            print(f"[serve] Model loaded → {type(_model).__name__}")
            return
        except Exception as e:
            print(f"[serve] Run ID load failed ({e}), falling back to disk scan.")

    # ── Strategy 2: Model Registry stage lookup ───────────────
    _model_uri = f"models:/{MODEL_NAME}/{MODEL_STAGE}"
    print(f"[serve] Loading from registry: {_model_uri}")
    try:
        _model = mlflow.sklearn.load_model(_model_uri)
        _loaded_at = time.time()
        print(f"[serve] Model loaded → {type(_model).__name__}")
        return
    except Exception as e:
        print(f"[serve] Registry load failed ({e}), falling back to disk scan.")

    # ── Strategy 3: Scan mlruns/ on disk ─────────────────────
    print("[serve] Scanning mlruns/ directory for model artifacts...")
    _model_uri = _find_model_uri_from_disk()
    print(f"[serve] Found model at: {_model_uri}")
    _model = mlflow.sklearn.load_model(_model_uri)
    _loaded_at = time.time()
    print(f"[serve] Model loaded → {type(_model).__name__}")


# ─────────────────────────────────────────────
# Lifespan
# ─────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield
    print("[serve] Shutting down.")


# ─────────────────────────────────────────────
# FastAPI App
# ─────────────────────────────────────────────
app = FastAPI(
    title="Iris Classifier API",
    description=(
        "MLflow-powered model serving endpoint. "
        f"Environment: **{ENV_NAME}** | Stage: **{MODEL_STAGE}**"
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ─────────────────────────────────────────────
# Schemas
# ─────────────────────────────────────────────
class IrisFeatures(BaseModel):
    sepal_length: float = Field(..., ge=0, le=20, example=5.1)
    sepal_width:  float = Field(..., ge=0, le=20, example=3.5)
    petal_length: float = Field(..., ge=0, le=20, example=1.4)
    petal_width:  float = Field(..., ge=0, le=20, example=0.2)


class PredictionResponse(BaseModel):
    predicted_class_id: int
    predicted_label:    str
    confidence:         float
    probabilities:      dict[str, float]
    model_uri:          str
    environment:        str


class HealthResponse(BaseModel):
    status:      str
    environment: str
    model_stage: str
    model_name:  str
    uptime_s:    Optional[float]


class ModelInfoResponse(BaseModel):
    model_uri:   str
    model_type:  str
    model_stage: str
    environment: str
    parameters:  dict
    loaded_at:   float


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health():
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return HealthResponse(
        status="healthy",
        environment=ENV_NAME,
        model_stage=MODEL_STAGE,
        model_name=MODEL_NAME,
        uptime_s=round(time.time() - _loaded_at, 1),
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["Monitoring"])
def model_info():
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return ModelInfoResponse(
        model_uri=_model_uri,
        model_type=type(_model).__name__,
        model_stage=MODEL_STAGE,
        environment=ENV_NAME,
        parameters=_model.get_params(),
        loaded_at=_loaded_at,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict(features: IrisFeatures):
    """
    Predict the Iris species from petal/sepal measurements.

    Example:
    ```json
    {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
    ```
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    sample = pd.DataFrame(
        [[features.sepal_length, features.sepal_width,
          features.petal_length, features.petal_width]],
        columns=IRIS_FEATURE_NAMES,
    )

    pred_id   = int(_model.predict(sample)[0])
    probs     = _model.predict_proba(sample)[0].tolist()
    confidence = round(float(probs[pred_id]), 4)

    return PredictionResponse(
        predicted_class_id=pred_id,
        predicted_label=IRIS_TARGET_NAMES[pred_id],
        confidence=confidence,
        probabilities={n: round(p, 4) for n, p in zip(IRIS_TARGET_NAMES, probs)},
        model_uri=_model_uri,
        environment=ENV_NAME,
    )
