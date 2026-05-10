"""
Model Training Script with MLflow Experiment Tracking
Trains 3 classifiers, logs experiments to MLflow, saves the best model.
"""
import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, ConfusionMatrixDisplay
)

from feature_engineering import get_pipeline, NUMERIC_FEATURES, CATEGORICAL_FEATURES

warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'heart_cleaned.csv')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
MLRUNS_DIR = os.path.join(BASE_DIR, 'mlruns')


MODELS = {
    'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
    'RandomForest': RandomForestClassifier(
        n_estimators=100, max_depth=5, random_state=42
    ),
    'XGBoost': XGBClassifier(
        n_estimators=100, max_depth=5, random_state=42,
        eval_metric='logloss', use_label_encoder=False
    ),
}


def load_data():
    """Load cleaned dataset and split into features/target."""
    df = pd.read_csv(DATA_PATH)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols]
    y = df['target']
    return X, y


def plot_confusion_matrix(y_true, y_pred, model_name, save_path):
    """Save confusion matrix plot."""
    fig, ax = plt.subplots(figsize=(6, 5))
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=['No Disease', 'Disease'])
    disp.plot(ax=ax, cmap='Blues')
    ax.set_title(f'Confusion Matrix — {model_name}')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_roc_curve(y_true, y_proba, model_name, save_path):
    """Save ROC curve plot."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f'{model_name} (AUC={auc:.3f})', linewidth=2)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'ROC Curve — {model_name}')
    ax.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_all_roc_curves(results, save_path):
    """Save combined ROC curves for all models."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(res['y_true'], res['y_proba'])
        auc = res['roc_auc']
        ax.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})', linewidth=2)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves — Model Comparison')
    ax.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def train_and_evaluate():
    """Train all models, log to MLflow, return results."""
    print("=" * 60)
    print("Heart Disease Classification — Training Pipeline")
    print("=" * 60)

    X, y = load_data()
    print(f"\nDataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Target: {dict(y.value_counts())}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    # Setup MLflow
    mlflow.set_tracking_uri(f"file:{MLRUNS_DIR}")
    mlflow.set_experiment("heart-disease-classification")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    best_model_name = None
    best_f1 = -1

    for model_name, model in MODELS.items():
        print(f"\n{'─' * 40}")
        print(f"Training: {model_name}")
        print(f"{'─' * 40}")

        pipeline = get_pipeline(model)

        # Cross-validation
        cv_results = cross_validate(
            pipeline, X_train, y_train, cv=cv,
            scoring=['accuracy', 'precision', 'recall', 'f1', 'roc_auc'],
            return_train_score=False
        )

        cv_metrics = {
            'cv_accuracy': cv_results['test_accuracy'].mean(),
            'cv_precision': cv_results['test_precision'].mean(),
            'cv_recall': cv_results['test_recall'].mean(),
            'cv_f1': cv_results['test_f1'].mean(),
            'cv_roc_auc': cv_results['test_roc_auc'].mean(),
        }

        print(f"  CV Accuracy:  {cv_metrics['cv_accuracy']:.4f} ± {cv_results['test_accuracy'].std():.4f}")
        print(f"  CV F1:        {cv_metrics['cv_f1']:.4f} ± {cv_results['test_f1'].std():.4f}")
        print(f"  CV ROC-AUC:   {cv_metrics['cv_roc_auc']:.4f} ± {cv_results['test_roc_auc'].std():.4f}")

        # Fit on full training set
        pipeline.fit(X_train, y_train)

        # Evaluate on test set
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        test_metrics = {
            'test_accuracy': accuracy_score(y_test, y_pred),
            'test_precision': precision_score(y_test, y_pred),
            'test_recall': recall_score(y_test, y_pred),
            'test_f1': f1_score(y_test, y_pred),
            'test_roc_auc': roc_auc_score(y_test, y_proba),
        }

        print(f"  Test Accuracy:  {test_metrics['test_accuracy']:.4f}")
        print(f"  Test F1:        {test_metrics['test_f1']:.4f}")
        print(f"  Test ROC-AUC:   {test_metrics['test_roc_auc']:.4f}")

        # Save plots
        cm_path = os.path.join(MODEL_DIR, f'{model_name}_confusion_matrix.png')
        roc_path = os.path.join(MODEL_DIR, f'{model_name}_roc_curve.png')
        plot_confusion_matrix(y_test, y_pred, model_name, cm_path)
        plot_roc_curve(y_test, y_proba, model_name, roc_path)

        # Log to MLflow
        with mlflow.start_run(run_name=model_name):
            # Parameters
            params = pipeline.named_steps['classifier'].get_params()
            for k, v in params.items():
                try:
                    mlflow.log_param(k, v)
                except Exception:
                    pass
            mlflow.log_param("model_type", model_name)
            mlflow.log_param("cv_folds", 5)
            mlflow.log_param("test_size", 0.2)
            mlflow.log_param("dataset_size", len(X))
            mlflow.log_param("n_features", X.shape[1])

            # Metrics
            for k, v in {**cv_metrics, **test_metrics}.items():
                mlflow.log_metric(k, round(v, 4))

            # Artifacts
            mlflow.log_artifact(cm_path)
            mlflow.log_artifact(roc_path)

            # Model
            mlflow.sklearn.log_model(pipeline, "model")

        results[model_name] = {
            **cv_metrics, **test_metrics,
            'pipeline': pipeline,
            'y_true': y_test,
            'y_pred': y_pred,
            'y_proba': y_proba,
            'roc_auc': test_metrics['test_roc_auc'],
        }

        if test_metrics['test_f1'] > best_f1:
            best_f1 = test_metrics['test_f1']
            best_model_name = model_name

    # Combined ROC plot
    all_roc_path = os.path.join(MODEL_DIR, 'all_roc_curves.png')
    plot_all_roc_curves(results, all_roc_path)

    # Save best model
    print(f"\n{'=' * 60}")
    print(f"Best Model: {best_model_name} (Test F1 = {best_f1:.4f})")
    print(f"{'=' * 60}")

    best_pipeline = results[best_model_name]['pipeline']
    model_path = os.path.join(MODEL_DIR, 'heart_disease_model.pkl')
    joblib.dump(best_pipeline, model_path)
    print(f"Saved best model to: {model_path}")

    # Save comparison summary
    summary = {}
    for name, res in results.items():
        summary[name] = {k: round(v, 4) for k, v in res.items()
                         if isinstance(v, (int, float, np.floating))}
    summary_path = os.path.join(MODEL_DIR, 'model_comparison.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    # Print comparison table
    print(f"\n{'Model':<22} {'CV Acc':>8} {'CV F1':>8} {'Test Acc':>9} {'Test F1':>8} {'Test AUC':>9}")
    print("─" * 66)
    for name, res in results.items():
        marker = " ★" if name == best_model_name else ""
        print(f"{name + marker:<22} {res['cv_accuracy']:>8.4f} {res['cv_f1']:>8.4f} "
              f"{res['test_accuracy']:>9.4f} {res['test_f1']:>8.4f} {res['test_roc_auc']:>9.4f}")

    return results, best_model_name


if __name__ == '__main__':
    train_and_evaluate()
