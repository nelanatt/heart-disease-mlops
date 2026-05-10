"""Generate the 10-page MLOps Assignment Report as DOCX."""
import os
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCREENSHOTS_DIR = os.path.join(BASE_DIR, 'screenshots')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
OUTPUT_PATH = os.path.join(BASE_DIR, 'report', 'MLOps_Assignment1_Report.docx')


def set_cell_shading(cell, color_hex):
    """Set cell background color."""
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    shading = OxmlElement('w:shd')
    shading.set(qn('w:fill'), color_hex)
    shading.set(qn('w:val'), 'clear')
    cell._tc.get_or_add_tcPr().append(shading)


def add_heading_styled(doc, text, level=1):
    """Add a heading with consistent styling."""
    h = doc.add_heading(text, level=level)
    return h


def add_image_if_exists(doc, path, width=Inches(5.5), caption=None):
    """Add an image to the document if the file exists."""
    if os.path.exists(path):
        doc.add_picture(path, width=width)
        last_paragraph = doc.paragraphs[-1]
        last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if caption:
            p = doc.add_paragraph(caption)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.runs[0].italic = True
            p.runs[0].font.size = Pt(9)
        return True
    else:
        doc.add_paragraph(f"[Image not available: {os.path.basename(path)}]")
        return False


def create_report():
    doc = Document()

    # Default font
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Calibri'
    font.size = Pt(11)

    # ============================================================
    # PAGE 1: Title Page
    # ============================================================
    for _ in range(4):
        doc.add_paragraph('')

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run('Heart Disease Prediction\nMLOps End-to-End Pipeline')
    run.font.size = Pt(28)
    run.bold = True
    run.font.color.rgb = RGBColor(0, 51, 102)

    doc.add_paragraph('')

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run('MLOps Assignment 1')
    run.font.size = Pt(18)
    run.font.color.rgb = RGBColor(100, 100, 100)

    doc.add_paragraph('')
    doc.add_paragraph('')

    info_lines = [
        ('Course:', 'S2-25_AMLCSZG523 — MLOps'),
        ('Student:', '[Student Name]'),
        ('Student ID:', '[Student ID]'),
        ('Date:', 'May 10, 2026'),
        ('Total Marks:', '50'),
    ]
    for label, value in info_lines:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(label + ' ')
        run.bold = True
        run.font.size = Pt(13)
        run = p.add_run(value)
        run.font.size = Pt(13)

    doc.add_page_break()

    # ============================================================
    # PAGE 2: Table of Contents + Executive Summary
    # ============================================================
    add_heading_styled(doc, 'Table of Contents', level=1)

    toc_items = [
        '1. Executive Summary',
        '2. Setup & Installation Instructions',
        '3. System Architecture',
        '4. Exploratory Data Analysis',
        '5. Model Development & Comparison',
        '6. Experiment Tracking with MLflow',
        '7. CI/CD Pipeline',
        '8. Containerization & Deployment',
        '9. Monitoring & Observability',
        '10. Conclusion & References',
    ]
    for item in toc_items:
        p = doc.add_paragraph(item)
        p.paragraph_format.space_after = Pt(4)

    doc.add_paragraph('')
    add_heading_styled(doc, '1. Executive Summary', level=1)

    doc.add_paragraph(
        'This report presents an end-to-end MLOps pipeline for predicting heart disease '
        'using the UCI Heart Disease (Cleveland) dataset. The project covers the complete '
        'machine learning lifecycle: data acquisition, exploratory data analysis, feature '
        'engineering, model training with experiment tracking, API serving, containerization, '
        'CI/CD automation, Kubernetes deployment, and monitoring.'
    )
    doc.add_paragraph(
        'Three classification models were trained and compared — Logistic Regression, '
        'Random Forest, and XGBoost. Logistic Regression achieved the best performance '
        'with a test F1-score of 0.8814 and AUC of 0.9665. The model is served via a '
        'FastAPI REST API, containerized with Docker, deployed on Kubernetes (Minikube) '
        'with 2 replicas and health probes, and monitored using Prometheus and Grafana.'
    )
    doc.add_paragraph(
        'The pipeline is fully automated with GitHub Actions CI/CD, running lint checks '
        '(flake8), 14 unit/integration tests (pytest), model training, and Docker builds '
        'on every push to the main branch.'
    )

    doc.add_page_break()

    # ============================================================
    # PAGE 3: Setup/Install + Architecture
    # ============================================================
    add_heading_styled(doc, '2. Setup & Installation Instructions', level=1)

    doc.add_paragraph('Prerequisites: Python 3.11+, pip, Git, Docker (optional), Minikube (optional)')

    doc.add_paragraph('')
    p = doc.add_paragraph()
    run = p.add_run('Quick Start:')
    run.bold = True

    code_lines = [
        'git clone https://github.com/<username>/heart-disease-mlops.git',
        'cd heart-disease-mlops',
        'pip install -r requirements.txt',
        '',
        '# Data pipeline',
        'python data/download_data.py',
        'python src/data_preprocessing.py',
        '',
        '# Train models (logs to MLflow)',
        'python src/train.py',
        '',
        '# Run API',
        'uvicorn app.main:app --host 0.0.0.0 --port 8000',
        '',
        '# Run tests',
        'pytest tests/ -v',
    ]
    for line in code_lines:
        p = doc.add_paragraph(line, style='List Bullet' if line and not line.startswith('#') else 'Normal')
        if line.startswith('#'):
            p.runs[0].italic = True

    doc.add_paragraph('')
    add_heading_styled(doc, '3. System Architecture', level=1)

    doc.add_paragraph(
        'The system follows a modular architecture with clear separation of concerns. '
        'Data flows from the UCI repository through preprocessing and feature engineering, '
        'into model training with MLflow tracking. The best model is serialized and served '
        'via a FastAPI application inside a Docker container, deployed to Kubernetes.'
    )

    arch_text = (
        'UCI Dataset → EDA Notebook → Feature Engineering → Model Training (3 models)\n'
        '                                                         ↓\n'
        '                                                    MLflow Tracking\n'
        '                                                         ↓\n'
        'Prometheus + Grafana ← FastAPI API ← Docker Container ← Best Model (joblib)\n'
        '                                         ↓\n'
        '                    GitHub Actions CI/CD → Kubernetes (Minikube, 2 replicas)'
    )
    p = doc.add_paragraph(arch_text)
    p.paragraph_format.space_before = Pt(6)
    for run in p.runs:
        run.font.name = 'Consolas'
        run.font.size = Pt(9)

    doc.add_page_break()

    # ============================================================
    # PAGE 4: EDA
    # ============================================================
    add_heading_styled(doc, '4. Exploratory Data Analysis', level=1)

    doc.add_paragraph(
        'The UCI Heart Disease (Cleveland) dataset contains 303 patient records with 13 '
        'clinical features and a binary target (presence/absence of heart disease). The '
        'dataset has a slight class imbalance: 164 no-disease (54.1%) vs 139 disease (45.9%).'
    )

    doc.add_paragraph(
        'Key Features: age, sex, chest pain type (cp), resting blood pressure (trestbps), '
        'serum cholesterol (chol), fasting blood sugar (fbs), resting ECG (restecg), '
        'max heart rate (thalach), exercise-induced angina (exang), ST depression (oldpeak), '
        'slope, number of colored vessels (ca), and thalassemia type (thal).'
    )

    doc.add_paragraph(
        'Missing Values: ca (4 missing) and thal (2 missing) — imputed with mode.'
    )

    add_heading_styled(doc, 'Target Distribution', level=2)
    add_image_if_exists(doc,
        os.path.join(SCREENSHOTS_DIR, 'eda_target_distribution.png'),
        width=Inches(5.0),
        caption='Figure 1: Target class distribution — 54.1% no-disease, 45.9% disease'
    )

    add_heading_styled(doc, 'Correlation Heatmap', level=2)
    add_image_if_exists(doc,
        os.path.join(SCREENSHOTS_DIR, 'eda_correlation_heatmap.png'),
        width=Inches(5.0),
        caption='Figure 2: Feature correlation heatmap — cp, thalach, exang, oldpeak show strongest correlations with target'
    )

    doc.add_paragraph('')
    p = doc.add_paragraph()
    run = p.add_run('Key EDA Insights:')
    run.bold = True

    insights = [
        'Chest pain type (cp) is the strongest predictor — asymptomatic type strongly correlates with disease.',
        'Maximum heart rate (thalach) is inversely related to disease presence.',
        'Exercise-induced angina (exang) and ST depression (oldpeak) are significant indicators.',
        'Cholesterol (chol) shows surprisingly weak correlation with heart disease.',
        'Males have higher disease prevalence in this dataset.',
    ]
    for insight in insights:
        doc.add_paragraph(insight, style='List Bullet')

    doc.add_page_break()

    # ============================================================
    # PAGE 5: Modeling
    # ============================================================
    add_heading_styled(doc, '5. Model Development & Comparison', level=1)

    doc.add_paragraph(
        'Three classification models were trained using scikit-learn pipelines with '
        'integrated preprocessing (StandardScaler for numeric, OneHotEncoder for categorical '
        'features). All models were evaluated using 5-fold Stratified Cross-Validation '
        'and a held-out test set (80/20 split, stratified).'
    )

    add_heading_styled(doc, 'Feature Engineering Pipeline', level=2)
    doc.add_paragraph(
        'A scikit-learn ColumnTransformer was used to build a reproducible preprocessing pipeline:\n'
        '• Numeric features (age, trestbps, chol, thalach, oldpeak): SimpleImputer(median) → StandardScaler\n'
        '• Categorical features (sex, cp, fbs, restecg, exang, slope, ca, thal): SimpleImputer(mode) → OneHotEncoder'
    )

    add_heading_styled(doc, 'Model Comparison', level=2)

    # Create comparison table
    table = doc.add_table(rows=4, cols=6)
    table.style = 'Light Grid Accent 1'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    headers = ['Model', 'CV Acc', 'CV F1', 'Test Acc', 'Test F1', 'Test AUC']
    for i, header in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = header
        cell.paragraphs[0].runs[0].bold = True

    data = [
        ['Logistic Regression ★', '0.8223', '0.7959', '0.8525', '0.8814', '0.9665'],
        ['Random Forest', '0.8264', '0.7996', '0.8361', '0.8621', '0.9481'],
        ['XGBoost', '0.8057', '0.7727', '0.8361', '0.8667', '0.9167'],
    ]
    for row_idx, row_data in enumerate(data):
        for col_idx, value in enumerate(row_data):
            table.rows[row_idx + 1].cells[col_idx].text = value

    doc.add_paragraph('')
    doc.add_paragraph(
        'Table 1: Model performance comparison. Logistic Regression was selected as the best model '
        'based on highest test F1-score (0.8814) and AUC (0.9665).'
    ).runs[0].italic = True

    add_heading_styled(doc, 'ROC Curves', level=2)
    add_image_if_exists(doc,
        os.path.join(MODELS_DIR, 'all_roc_curves.png'),
        width=Inches(4.5),
        caption='Figure 3: ROC curves for all three models'
    )

    add_heading_styled(doc, 'Model Selection Rationale', level=2)
    doc.add_paragraph(
        'Logistic Regression was selected as the production model because:\n'
        '1. Highest test F1-score (0.8814) — critical for balanced precision/recall in medical diagnosis\n'
        '2. Highest AUC (0.9665) — best discrimination between classes\n'
        '3. Simplest model — most interpretable for clinical decision support\n'
        '4. Fastest inference — minimal latency for API serving\n'
        '5. Smallest model size — efficient containerization'
    )

    doc.add_page_break()

    # ============================================================
    # PAGE 6: MLflow
    # ============================================================
    add_heading_styled(doc, '6. Experiment Tracking with MLflow', level=1)

    doc.add_paragraph(
        'MLflow was used for experiment tracking, logging all training runs with parameters, '
        'metrics, and artifacts. Each model run was tracked under the experiment '
        '"heart-disease-classification".'
    )

    add_heading_styled(doc, 'What was tracked per run:', level=2)

    tracked_items = [
        'Parameters: model type, hyperparameters, CV folds, test size, dataset size, feature count',
        'CV Metrics: accuracy, precision, recall, F1, ROC-AUC (5-fold averages)',
        'Test Metrics: accuracy, precision, recall, F1, ROC-AUC',
        'Artifacts: confusion matrix plot, ROC curve plot, serialized model (sklearn pipeline)',
    ]
    for item in tracked_items:
        doc.add_paragraph(item, style='List Bullet')

    doc.add_paragraph('')
    doc.add_paragraph(
        'MLflow tracking data is stored locally in the mlruns/ directory. The MLflow UI '
        'can be launched with "mlflow ui --port 5000" to compare experiments interactively.'
    )

    add_heading_styled(doc, 'MLflow Benefits in this Project:', level=2)
    benefits = [
        'Reproducibility — exact parameters and code versions are logged for each run',
        'Comparison — side-by-side metric comparison across all 3 models',
        'Model Registry — models can be promoted from staging to production',
        'Artifact Management — confusion matrices and ROC curves stored with runs',
    ]
    for b in benefits:
        doc.add_paragraph(b, style='List Bullet')

    add_heading_styled(doc, 'Confusion Matrices', level=2)
    add_image_if_exists(doc,
        os.path.join(MODELS_DIR, 'LogisticRegression_confusion_matrix.png'),
        width=Inches(3.5),
        caption='Figure 4: Confusion matrix — Logistic Regression (best model)'
    )

    doc.add_page_break()

    # ============================================================
    # PAGE 7: CI/CD
    # ============================================================
    add_heading_styled(doc, '7. CI/CD Pipeline', level=1)

    doc.add_paragraph(
        'A GitHub Actions CI/CD pipeline automates quality checks, testing, training, and '
        'Docker builds on every push to the main branch. The pipeline is defined in '
        '.github/workflows/ci-cd.yml.'
    )

    add_heading_styled(doc, 'Pipeline Stages', level=2)

    stages = [
        ('1. Lint (Code Quality)', 'flake8 checks src/, app/, tests/ with max-line-length=120'),
        ('2. Test (Unit & Integration)', 'Installs dependencies, runs data pipeline, trains models, '
         'then executes 14 pytest tests covering data preprocessing, model inference, and API endpoints'),
        ('3. Docker Build & Test', 'Builds the Docker image and verifies the container starts '
         'and responds to health checks'),
    ]
    for title, desc in stages:
        p = doc.add_paragraph()
        run = p.add_run(title + ': ')
        run.bold = True
        p.add_run(desc)

    doc.add_paragraph('')

    pipeline_flow = 'Push to main → Lint (flake8) → Test (pytest, 14 tests) → Docker Build → Health Check'
    p = doc.add_paragraph(pipeline_flow)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.runs[0].bold = True

    doc.add_paragraph('')
    doc.add_paragraph(
        'The pipeline uses sequential job dependencies (needs: keyword) to ensure each stage '
        'passes before proceeding to the next. Test results are uploaded as artifacts for '
        'post-run analysis.'
    )

    add_heading_styled(doc, 'Test Coverage', level=2)

    test_table = doc.add_table(rows=4, cols=3)
    test_table.style = 'Light Grid Accent 1'
    test_table.alignment = WD_TABLE_ALIGNMENT.CENTER

    test_headers = ['Test File', 'Tests', 'Coverage']
    for i, h in enumerate(test_headers):
        test_table.rows[0].cells[i].text = h
        test_table.rows[0].cells[i].paragraphs[0].runs[0].bold = True

    test_data = [
        ['test_data_preprocessing.py', '5', 'Data loading, missing values, target binarization'],
        ['test_model.py', '4', 'Model loading, predictions, confidence scores'],
        ['test_api.py', '5', 'API endpoints (/, /health, /predict), validation'],
    ]
    for r_idx, r_data in enumerate(test_data):
        for c_idx, val in enumerate(r_data):
            test_table.rows[r_idx + 1].cells[c_idx].text = val

    doc.add_paragraph('')
    doc.add_paragraph('Table 2: Test suite — 14 tests, all passing').runs[0].italic = True

    doc.add_page_break()

    # ============================================================
    # PAGE 8: Containerization & Deployment
    # ============================================================
    add_heading_styled(doc, '8. Containerization & Deployment', level=1)

    add_heading_styled(doc, 'Docker', level=2)
    doc.add_paragraph(
        'The application is containerized using Docker with a multi-layer Dockerfile '
        'optimized for small image size and security:'
    )

    docker_features = [
        'Base image: python:3.11-slim (minimal footprint)',
        'Non-root user (appuser) for security',
        'Health check: curl -f http://localhost:8000/health every 30s',
        'Exposed port: 8000',
        'CMD: uvicorn app.main:app --host 0.0.0.0 --port 8000',
    ]
    for f in docker_features:
        doc.add_paragraph(f, style='List Bullet')

    doc.add_paragraph('')
    p = doc.add_paragraph()
    run = p.add_run('Docker Commands:')
    run.bold = True

    docker_cmds = [
        'docker build -t heart-disease-api:latest .',
        'docker run -d -p 8000:8000 heart-disease-api:latest',
        'curl http://localhost:8000/health',
    ]
    for cmd in docker_cmds:
        p = doc.add_paragraph(cmd)
        for r in p.runs:
            r.font.name = 'Consolas'
            r.font.size = Pt(10)

    add_heading_styled(doc, 'Kubernetes Deployment', level=2)
    doc.add_paragraph(
        'The application is deployed to Kubernetes (Minikube) with the following configuration:'
    )

    k8s_features = [
        'Deployment: 2 replicas for high availability',
        'Readiness Probe: HTTP GET /health:8000, initial delay 10s, period 5s',
        'Liveness Probe: HTTP GET /health:8000, initial delay 15s, period 10s',
        'Resource limits: 512Mi memory, 500m CPU per pod',
        'Service: LoadBalancer type, port 80 → targetPort 8000',
        'ImagePullPolicy: Never (for local Minikube builds)',
    ]
    for f in k8s_features:
        doc.add_paragraph(f, style='List Bullet')

    doc.add_paragraph('')
    p = doc.add_paragraph()
    run = p.add_run('Kubernetes Commands:')
    run.bold = True

    k8s_cmds = [
        'minikube start --driver=docker',
        'eval $(minikube docker-env)',
        'docker build -t heart-disease-api:latest .',
        'kubectl apply -f k8s/',
        'kubectl get pods',
        'minikube service heart-disease-service --url',
    ]
    for cmd in k8s_cmds:
        p = doc.add_paragraph(cmd)
        for r in p.runs:
            r.font.name = 'Consolas'
            r.font.size = Pt(10)

    doc.add_page_break()

    # ============================================================
    # PAGE 9: Monitoring
    # ============================================================
    add_heading_styled(doc, '9. Monitoring & Observability', level=1)

    doc.add_paragraph(
        'The monitoring stack uses Prometheus for metrics collection and Grafana for '
        'visualization, with structured request logging built into the FastAPI application.'
    )

    add_heading_styled(doc, 'Prometheus Metrics', level=2)
    doc.add_paragraph(
        'The FastAPI application exposes Prometheus metrics at /metrics via the '
        'prometheus-fastapi-instrumentator library. Metrics include:'
    )

    metrics = [
        'http_requests_total — total request count by method, endpoint, status',
        'http_request_duration_seconds — request latency histogram',
        'http_requests_in_progress — current concurrent requests',
        'Custom prediction metrics logged via structured logging',
    ]
    for m in metrics:
        doc.add_paragraph(m, style='List Bullet')

    add_heading_styled(doc, 'Grafana Dashboard', level=2)
    doc.add_paragraph(
        'Grafana is configured with Prometheus as a data source. Key dashboard panels include:\n'
        '• Request rate (requests/second)\n'
        '• Response latency (p50, p95, p99)\n'
        '• Error rate by status code\n'
        '• Prediction distribution (disease vs no-disease)'
    )

    add_heading_styled(doc, 'Request Logging', level=2)
    doc.add_paragraph(
        'Every API request is logged with structured fields via middleware:\n'
        '• Timestamp, HTTP method, path, status code, duration\n'
        '• Prediction requests additionally log: prediction result, confidence, risk level\n'
        '• Log format: "2026-05-10 14:30:00 | INFO | POST /predict | 200 | 0.015s"'
    )

    doc.add_paragraph('')
    p = doc.add_paragraph()
    run = p.add_run('Monitoring Stack Commands:')
    run.bold = True

    mon_cmds = [
        'cd monitoring',
        'docker-compose -f docker-compose-monitoring.yml up -d',
        '# Prometheus: http://localhost:9090',
        '# Grafana: http://localhost:3000 (admin/admin)',
    ]
    for cmd in mon_cmds:
        p = doc.add_paragraph(cmd)
        for r in p.runs:
            r.font.name = 'Consolas'
            r.font.size = Pt(10)

    doc.add_page_break()

    # ============================================================
    # PAGE 10: Conclusion
    # ============================================================
    add_heading_styled(doc, '10. Conclusion', level=1)

    doc.add_paragraph(
        'This project demonstrates a complete MLOps pipeline for heart disease prediction, '
        'covering all stages from data acquisition to production monitoring. Key achievements:'
    )

    achievements = [
        'Built a reproducible ML pipeline with scikit-learn Pipelines and MLflow tracking',
        'Trained and compared 3 models — Logistic Regression achieved best F1 (0.88) and AUC (0.97)',
        'Developed a production-ready FastAPI serving layer with Pydantic validation',
        'Containerized with Docker following security best practices (non-root, healthcheck)',
        'Automated CI/CD with GitHub Actions (lint → test → train → docker build)',
        'Deployed to Kubernetes with high availability (2 replicas, health probes)',
        'Implemented monitoring with Prometheus metrics and Grafana dashboards',
        'Achieved 100% test pass rate across 14 unit and integration tests',
    ]
    for a in achievements:
        doc.add_paragraph(a, style='List Bullet')

    doc.add_paragraph('')
    add_heading_styled(doc, 'GitHub Repository', level=2)
    doc.add_paragraph('https://github.com/<username>/heart-disease-mlops')

    add_heading_styled(doc, 'References', level=2)

    references = [
        '1. Janosi, A., et al. "Heart Disease Data Set." UCI Machine Learning Repository, 1988. '
        'https://archive.ics.uci.edu/ml/datasets/heart+Disease',
        '2. scikit-learn: Machine Learning in Python. https://scikit-learn.org/',
        '3. MLflow: Open Source Platform for ML Lifecycle. https://mlflow.org/',
        '4. FastAPI: Modern Web Framework for Python. https://fastapi.tiangolo.com/',
        '5. Docker: Container Platform. https://www.docker.com/',
        '6. Kubernetes: Container Orchestration. https://kubernetes.io/',
        '7. Prometheus: Monitoring System. https://prometheus.io/',
        '8. Grafana: Observability Platform. https://grafana.com/',
    ]
    for ref in references:
        p = doc.add_paragraph(ref)
        p.paragraph_format.space_after = Pt(2)
        p.runs[0].font.size = Pt(10)

    # Save
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    doc.save(OUTPUT_PATH)
    print(f"Report saved to: {OUTPUT_PATH}")
    print(f"Total paragraphs: {len(doc.paragraphs)}")


if __name__ == '__main__':
    create_report()
