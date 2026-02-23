"""
train.py — MLflow Tracking + Models + Model Registry Demo

Demonstrates all four MLflow components:
  1. Tracking  : log params, metrics, artifacts
  2. Projects  : this script is an entry point in MLproject
  3. Models    : log model with signature
  4. Registry  : register and stage the model

Usage (direct):
    python train.py --n_estimators 100 --max_depth 5

Usage (via MLflow Projects):
    mlflow run . -e train -P n_estimators=200 -P max_depth=5
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving figures
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

# ─────────────────────────────────────────────
# 0. CLI Arguments
# ─────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="Train Iris classifier with MLflow")
    parser.add_argument("--n_estimators",  type=int,   default=100,  help="Number of trees")
    parser.add_argument("--max_depth",     type=int,   default=5,    help="Max tree depth (None = unlimited)")
    parser.add_argument("--test_size",     type=float, default=0.2,  help="Train-test split ratio")
    parser.add_argument("--random_state",  type=int,   default=42,   help="Random seed")
    return parser.parse_args()


# ─────────────────────────────────────────────
# 1. Data Loading
# ─────────────────────────────────────────────
def load_data(test_size: float, random_state: int):
    iris = load_iris(as_frame=True)
    X, y = iris.data, iris.target
    target_names = iris.target_names

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test, target_names


# ─────────────────────────────────────────────
# 2. Plot Helpers
# ─────────────────────────────────────────────
def save_confusion_matrix(y_test, y_pred, target_names, path: str):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix — Iris Random Forest")
    plt.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_feature_importance(model, feature_names, path: str):
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(len(importances)), importances[indices], color="steelblue")
    ax.set_xticks(range(len(importances)))
    ax.set_xticklabels([feature_names[i] for i in indices], rotation=30, ha="right")
    ax.set_title("Feature Importances — Iris Random Forest")
    ax.set_ylabel("Importance")
    plt.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ─────────────────────────────────────────────
# 3. Main Training + MLflow
# ─────────────────────────────────────────────
def main():
    args = parse_args()

    # ── MLflow setup ──────────────────────────
    # Component 1: Tracking — point to the local DB
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Iris Classification")
    REGISTERED_MODEL = "iris-classifier"

    # ── Load data ─────────────────────────────
    X_train, X_test, y_train, y_test, target_names = load_data(
        args.test_size, args.random_state
    )

    print(f"\n{'='*55}")
    print(f"  Training Iris Random Forest")
    print(f"  n_estimators = {args.n_estimators}")
    print(f"  max_depth    = {args.max_depth}")
    print(f"{'='*55}\n")

    # ── MLflow Run ────────────────────────────
    with mlflow.start_run(run_name=f"rf-n{args.n_estimators}-d{args.max_depth}") as run:
        run_id = run.info.run_id
        print(f"MLflow Run ID: {run_id}")

        # ── Component 1: TRACKING — log params ────
        mlflow.log_params({
            "n_estimators":  args.n_estimators,
            "max_depth":     args.max_depth,
            "test_size":     args.test_size,
            "random_state":  args.random_state,
        })
        mlflow.set_tags({
            "model_type":   "RandomForestClassifier",
            "dataset":      "iris",
            "framework":    "scikit-learn",
        })

        # ── Train model ───────────────────────────
        model = RandomForestClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth if args.max_depth > 0 else None,
            random_state=args.random_state,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # ── Component 1: TRACKING — log metrics ───
        acc = accuracy_score(y_test, y_pred)
        f1  = f1_score(y_test, y_pred, average="weighted")

        mlflow.log_metric("accuracy", round(acc, 4))
        mlflow.log_metric("f1_weighted", round(f1, 4))
        mlflow.log_metric("n_train_samples", len(X_train))
        mlflow.log_metric("n_test_samples",  len(X_test))

        print(f"\nAccuracy : {acc:.4f}")
        print(f"F1 Score : {f1:.4f}")
        print(f"\nClassification Report:\n")
        print(classification_report(y_test, y_pred, target_names=target_names))

        # ── Component 1: TRACKING — log artifacts ─
        os.makedirs("outputs", exist_ok=True)

        cm_path = "outputs/confusion_matrix.png"
        save_confusion_matrix(y_test, y_pred, target_names, cm_path)
        mlflow.log_artifact(cm_path, artifact_path="plots")

        fi_path = "outputs/feature_importance.png"
        save_feature_importance(model, list(X_train.columns), fi_path)
        mlflow.log_artifact(fi_path, artifact_path="plots")

        # Log classification report as text
        report = classification_report(y_test, y_pred, target_names=target_names)
        mlflow.log_text(report, "classification_report.txt")

        # Log a sample of training data
        X_train.assign(target=y_train.values).to_csv("outputs/train_sample.csv", index=False)
        mlflow.log_artifact("outputs/train_sample.csv", artifact_path="data")

        # ── Component 3: MODELS — log model ───────
        signature = infer_signature(X_train, model.predict(X_train))
        input_example = X_train.head(3)

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=input_example,
            registered_model_name=REGISTERED_MODEL,   # registers atomically
        )

        print(f"\nModel logged  : {model_info.model_uri}")
        print(f"Model artifact: {model_info.artifact_path}")

    # ── Component 4: MODEL REGISTRY — stage ───
    client = MlflowClient()

    # Get the latest version we just registered
    versions = client.get_latest_versions(REGISTERED_MODEL, stages=["None"])
    if versions:
        latest = versions[-1]
        version_num = latest.version

        # Add a description
        client.update_model_version(
            name=REGISTERED_MODEL,
            version=version_num,
            description=(
                f"Random Forest | n_estimators={args.n_estimators} "
                f"max_depth={args.max_depth} | accuracy={acc:.4f} f1={f1:.4f}"
            ),
        )

        # Transition to Staging
        client.transition_model_version_stage(
            name=REGISTERED_MODEL,
            version=version_num,
            stage="Staging",
            archive_existing_versions=False,
        )

        print(f"\nModel Registry:")
        print(f"  Name    : {REGISTERED_MODEL}")
        print(f"  Version : {version_num}")
        print(f"  Stage   : Staging")
        print(f"\nTo promote to Production run:")
        print(f"  python -c \"")
        print(f"    from mlflow.tracking import MlflowClient; import mlflow")
        print(f"    mlflow.set_tracking_uri('sqlite:///mlflow.db')")
        print(f"    MlflowClient().transition_model_version_stage(")
        print(f"        name='{REGISTERED_MODEL}', version='{version_num}', stage='Production'")
        print(f"    )\"")

    print(f"\n{'='*55}")
    print(f"  Done! Open the MLflow UI to inspect:")
    print(f"  mlflow ui --backend-store-uri sqlite:///mlflow.db")
    print(f"  http://localhost:5000")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
