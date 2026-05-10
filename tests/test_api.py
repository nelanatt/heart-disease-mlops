"""Integration tests for the FastAPI prediction API."""
import pytest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastapi.testclient import TestClient
from app.main import app


SAMPLE_PATIENT = {
    "age": 63, "sex": 1, "cp": 1, "trestbps": 145, "chol": 233,
    "fbs": 1, "restecg": 2, "thalach": 150, "exang": 0,
    "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6
}


@pytest.fixture(scope="module")
def client():
    """Create TestClient with lifespan events (model loading)."""
    with TestClient(app) as c:
        yield c


def test_root(client):
    """Test root endpoint returns 200."""
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_health(client):
    """Test health endpoint returns healthy status."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


def test_predict_valid_input(client):
    """Test prediction with valid patient data."""
    response = client.post("/predict", json=SAMPLE_PATIENT)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert "confidence" in data
    assert "risk_level" in data
    assert data["prediction"] in (0, 1)
    assert 0.0 <= data["confidence"] <= 1.0
    assert data["risk_level"] in ("Low Risk", "High Risk")


def test_predict_invalid_input(client):
    """Test prediction with invalid data returns 422."""
    response = client.post("/predict", json={"age": -1})
    assert response.status_code == 422


def test_predict_response_schema(client):
    """Test that response matches expected schema."""
    response = client.post("/predict", json=SAMPLE_PATIENT)
    data = response.json()
    assert isinstance(data["prediction"], int)
    assert isinstance(data["confidence"], float)
    assert isinstance(data["risk_level"], str)
