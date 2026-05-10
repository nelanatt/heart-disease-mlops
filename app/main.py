"""Heart Disease Prediction API — FastAPI application."""
import os
import sys
import logging
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI, HTTPException, Request
from prometheus_fastapi_instrumentator import Instrumentator

# Add project root to path for imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from app.schemas import PatientData, PredictionResponse
from src.predict import load_model, predict

# Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s'
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app):
    """Load model on startup."""
    logger.info("Loading model...")
    app.state.model = load_model()
    logger.info("Model loaded successfully")
    yield


# FastAPI app
app = FastAPI(
    title="Heart Disease Prediction API",
    description="Predicts heart disease using UCI Cleveland dataset model",
    version="1.0.0",
    lifespan=lifespan,
)

# Prometheus metrics
Instrumentator().instrument(app).expose(app)


@app.middleware("http")
async def log_requests(request, call_next):
    start = datetime.now()
    response = await call_next(request)
    duration = (datetime.now() - start).total_seconds()
    logger.info(f"{request.method} {request.url.path} | {response.status_code} | {duration:.3f}s")
    return response


@app.get("/")
async def root():
    return {
        "message": "Heart Disease Prediction API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
async def health(request: Request):
    model = getattr(request.app.state, 'model', None)
    return {
        "status": "healthy",
        "model_loaded": model is not None,
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict_endpoint(patient: PatientData, request: Request):
    model = getattr(request.app.state, 'model', None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    data_dict = patient.model_dump()
    prediction, confidence = predict(model, data_dict)
    risk_level = "High Risk" if prediction == 1 else "Low Risk"

    logger.info(f"Prediction: {prediction} | Confidence: {confidence:.3f} | Risk: {risk_level}")

    return PredictionResponse(
        prediction=prediction,
        confidence=round(confidence, 4),
        risk_level=risk_level,
    )
