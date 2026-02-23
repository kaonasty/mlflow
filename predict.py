"""
predict.py — MLflow Models: Load from Registry and Predict

Demonstrates how to load a model from the MLflow Model Registry
and run inference on new data.

Usage:
    # Load latest Production model
    python predict.py

    # Load specific version
    python predict.py --model_uri "models:/iris-classifier/1"

    # Load by run ID
    python predict.py --model_uri "runs:/<RUN_ID>/model"

    # Via MLflow Projects
    mlflow run . -e predict -P model_uri="models:/iris-classifier/Staging"
"""

import argparse
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

IRIS_TARGET_NAMES = ["setosa", "versicolor", "virginica"]
IRIS_FEATURE_NAMES = ["sepal length (cm)", "sepal width (cm)",
                       "petal length (cm)", "petal width (cm)"]


def parse_args():
    parser = argparse.ArgumentParser(description="Run Iris prediction using MLflow model")
    parser.add_argument(
        "--model_uri",
        type=str,
        default="models:/iris-classifier/Staging",
        help="MLflow model URI (models:/<name>/<stage|version> or runs:/<id>/model)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # ── MLflow setup ──────────────────────────────────────
    # Component 4: Model Registry — connect to the same backend
    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    print(f"\n{'='*55}")
    print(f"  MLflow Prediction")
    print(f"  Model URI: {args.model_uri}")
    print(f"{'='*55}\n")

    # ── Component 3: MODELS — load from registry ──────────
    print("Loading model from MLflow Model Registry...")
    model = mlflow.sklearn.load_model(args.model_uri)
    print(f"  Model type  : {type(model).__name__}")
    print(f"  Parameters  : {model.get_params()}\n")

    # ── Sample data to predict ────────────────────────────
    # A small set of hand-crafted Iris samples (ground truth in comments)
    sample_data = pd.DataFrame(
        data=[
            [5.1, 3.5, 1.4, 0.2],   # → setosa
            [6.7, 3.1, 4.7, 1.5],   # → versicolor
            [6.3, 3.3, 6.0, 2.5],   # → virginica
            [4.9, 3.0, 1.4, 0.2],   # → setosa
            [5.8, 2.7, 5.1, 1.9],   # → virginica
        ],
        columns=IRIS_FEATURE_NAMES,
    )

    # ── Predict ───────────────────────────────────────────
    predictions = model.predict(sample_data)
    probabilities = model.predict_proba(sample_data)

    # ── Display results ───────────────────────────────────
    print("=" * 55)
    print(f"{'Sample':<8} {'Predicted Class':<18} {'Confidence':<12}")
    print("-" * 55)
    for i, (pred, probs) in enumerate(zip(predictions, probabilities)):
        label = IRIS_TARGET_NAMES[pred]
        confidence = f"{probs[pred]*100:.1f}%"
        print(f"  [{i+1}]    {label:<18} {confidence}")

    print("-" * 55)
    print("\nFull probability distribution:")
    print(f"{'Sample':<8} {IRIS_TARGET_NAMES[0]:<14} {IRIS_TARGET_NAMES[1]:<14} {IRIS_TARGET_NAMES[2]:<14}")
    print("-" * 55)
    for i, probs in enumerate(probabilities):
        row = "  [{:d}]    {:.3f}         {:.3f}         {:.3f}".format(
            i + 1, probs[0], probs[1], probs[2]
        )
        print(row)

    print(f"\n{'='*55}")
    print("  Prediction complete!")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
