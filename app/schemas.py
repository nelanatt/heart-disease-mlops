"""Pydantic request/response models for the Heart Disease Prediction API."""
from pydantic import BaseModel, Field


class PatientData(BaseModel):
    """Input schema for patient health data."""
    age: int = Field(..., ge=0, le=120, description="Age in years")
    sex: int = Field(..., ge=0, le=1, description="0=Female, 1=Male")
    cp: int = Field(..., ge=1, le=4, description="Chest pain type (1-4)")
    trestbps: int = Field(..., ge=50, le=300, description="Resting blood pressure (mm Hg)")
    chol: int = Field(..., ge=50, le=600, description="Serum cholesterol (mg/dl)")
    fbs: int = Field(..., ge=0, le=1, description="Fasting blood sugar > 120 mg/dl")
    restecg: int = Field(..., ge=0, le=2, description="Resting ECG results (0-2)")
    thalach: int = Field(..., ge=50, le=250, description="Maximum heart rate achieved")
    exang: int = Field(..., ge=0, le=1, description="Exercise-induced angina")
    oldpeak: float = Field(..., ge=0.0, le=10.0, description="ST depression induced by exercise")
    slope: int = Field(..., ge=1, le=3, description="Slope of peak exercise ST segment")
    ca: int = Field(..., ge=0, le=3, description="Number of major vessels colored by fluoroscopy")
    thal: int = Field(..., description="Thalassemia type (3=normal, 6=fixed defect, 7=reversible)")

    model_config = {"json_schema_extra": {
        "examples": [{
            "age": 63, "sex": 1, "cp": 1, "trestbps": 145, "chol": 233,
            "fbs": 1, "restecg": 2, "thalach": 150, "exang": 0,
            "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6
        }]
    }}


class PredictionResponse(BaseModel):
    """Output schema for prediction results."""
    prediction: int = Field(..., description="0=No Disease, 1=Disease")
    confidence: float = Field(..., description="Probability of the predicted class")
    risk_level: str = Field(..., description="Low Risk or High Risk")
