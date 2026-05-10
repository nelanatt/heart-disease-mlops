"""Unit tests for model loading and prediction."""
import pytest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.predict import load_model, predict


SAMPLE_PATIENT = {
    "age": 63, "sex": 1, "cp": 1, "trestbps": 145, "chol": 233,
    "fbs": 1, "restecg": 2, "thalach": 150, "exang": 0,
    "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6
}


@pytest.fixture
def model():
    return load_model()


def test_model_loads(model):
    """Test that saved model can be loaded from disk."""
    assert model is not None


def test_prediction_values(model):
    """Test that predictions are 0 or 1 with valid confidence."""
    pred, conf = predict(model, SAMPLE_PATIENT)
    assert pred in (0, 1)
    assert 0.0 <= conf <= 1.0


def test_prediction_returns_tuple(model):
    """Test that predict returns (prediction, confidence) tuple."""
    result = predict(model, SAMPLE_PATIENT)
    assert len(result) == 2


def test_prediction_confidence_sum(model):
    """Test that probabilities for both classes sum to 1."""
    import joblib
    import pandas as pd
    from src.predict import FEATURE_COLUMNS

    df = pd.DataFrame([SAMPLE_PATIENT])
    df = df[FEATURE_COLUMNS]
    proba = model.predict_proba(df)[0]
    assert abs(sum(proba) - 1.0) < 1e-6
