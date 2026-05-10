"""Inference helper — load model and make predictions."""
import os
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, 'models', 'heart_disease_model.pkl')

FEATURE_COLUMNS = [
    'age', 'trestbps', 'chol', 'thalach', 'oldpeak',
    'sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal'
]


def load_model(path=None):
    """Load the trained sklearn pipeline from disk."""
    path = path or DEFAULT_MODEL_PATH
    return joblib.load(path)


def predict(model, data_dict):
    """Make a prediction from a dictionary of patient features.

    Returns:
        tuple: (prediction: int, confidence: float)
    """
    df = pd.DataFrame([data_dict])
    # Ensure column order matches training
    df = df[FEATURE_COLUMNS]

    prediction = int(model.predict(df)[0])
    proba = model.predict_proba(df)[0]
    confidence = float(proba[prediction])

    return prediction, confidence
