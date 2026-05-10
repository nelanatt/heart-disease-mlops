# Heart Disease Prediction — MLOps Pipeline

End-to-end ML pipeline for heart disease classification using the UCI Heart Disease (Cleveland) dataset.

## Quick Start

```bash
# Clone and setup
git clone https://github.com/<username>/heart-disease-mlops.git
cd heart-disease-mlops
python -m venv venv && venv\Scripts\activate  # Windows
pip install -r requirements.txt

# Download and preprocess data
python data/download_data.py
python src/data_preprocessing.py

# Train models (logs to MLflow)
python src/train.py

# View MLflow UI
mlflow ui --port 5000

# Run API locally
uvicorn app.main:app --host 0.0.0.0 --port 8000

# Run tests
pytest tests/ -v
```

## Project Structure

```
heart-disease-mlops/
├── data/               # Data download & raw CSV
├── src/                # ML pipeline (preprocessing, features, training, inference)
├── app/                # FastAPI application
├── tests/              # Unit & integration tests (14 tests)
├── notebooks/          # EDA notebook with visualizations
├── models/             # Saved model artifacts
├── k8s/                # Kubernetes deployment manifests
├── monitoring/         # Prometheus + Grafana config
├── .github/workflows/  # CI/CD pipeline (GitHub Actions)
├── Dockerfile          # Container for model-serving API
└── requirements.txt    # Python dependencies
```

## Dataset

- **Source:** [UCI Heart Disease](https://archive.ics.uci.edu/ml/datasets/heart+Disease) (Cleveland subset)
- **Samples:** 303 patients, 13 features, binary target
- **Target:** 0 = No disease (54.1%), 1 = Disease present (45.9%)

## Models Trained

| Model | Test F1 | Test AUC |
|-------|---------|----------|
| **Logistic Regression** ★ | **0.8814** | **0.9665** |
| XGBoost | 0.8667 | 0.9167 |
| Random Forest | 0.8621 | 0.9481 |

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Welcome page |
| GET | `/health` | Health check |
| POST | `/predict` | Predict heart disease |
| GET | `/docs` | Swagger UI (auto-generated) |
| GET | `/metrics` | Prometheus metrics |

### Example Request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age":63,"sex":1,"cp":1,"trestbps":145,"chol":233,"fbs":1,"restecg":2,"thalach":150,"exang":0,"oldpeak":2.3,"slope":3,"ca":0,"thal":6}'
```

### Example Response

```json
{"prediction": 0, "confidence": 0.8234, "risk_level": "Low Risk"}
```

## Docker

```bash
docker build -t heart-disease-api:latest .
docker run -d -p 8000:8000 heart-disease-api:latest
curl http://localhost:8000/health
```

## Kubernetes (Minikube)

```bash
minikube start --driver=docker
eval $(minikube docker-env)
docker build -t heart-disease-api:latest .
kubectl apply -f k8s/
kubectl get pods
minikube service heart-disease-service --url
```

## Monitoring

```bash
cd monitoring
docker-compose -f docker-compose-monitoring.yml up -d
# Prometheus: http://localhost:9090
# Grafana: http://localhost:3000 (admin/admin)
```

## CI/CD Pipeline

GitHub Actions: lint (flake8) → test (pytest) → train → docker build

## Tech Stack

Python 3.11, scikit-learn, XGBoost, MLflow, FastAPI, Docker, Kubernetes, Prometheus, Grafana, GitHub Actions, pytest
