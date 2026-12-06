"""Train and persist the Diabetes Prediction SVM pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn
from sklearn import svm
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = BASE_DIR / "diabetes.csv"
DEFAULT_MODEL_PATH = BASE_DIR / "model" / "diabetes_svm_pipeline.joblib"

FEATURE_COLUMNS: list[str] = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET_COLUMN = "Outcome"


def train_model(
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
) -> tuple[Pipeline, dict[str, Any]]:
    """Train a StandardScaler + Linear SVC pipeline and return it with metrics."""
    df = pd.read_csv(dataset_path)
    x = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        stratify=y,
        random_state=2,
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", svm.SVC(kernel="linear", probability=True, random_state=2)),
        ]
    )
    pipeline.fit(x_train, y_train)

    train_preds = pipeline.predict(x_train)
    test_preds = pipeline.predict(x_test)

    metrics: dict[str, Any] = {
        "train_accuracy": float(accuracy_score(y_train, train_preds)),
        "test_accuracy": float(accuracy_score(y_test, test_preds)),
        "test_precision": float(precision_score(y_test, test_preds)),
        "test_recall": float(recall_score(y_test, test_preds)),
        "dataset_rows": int(len(df)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "positive_rate": float(y.mean()),
    }
    return pipeline, metrics


def save_artifact(
    pipeline: Pipeline,
    metrics: dict[str, Any],
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> Path:
    """Save the trained pipeline and metadata with joblib."""
    output_path = Path(model_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": pipeline,
        "feature_columns": FEATURE_COLUMNS,
        "metrics": metrics,
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump(artifact, output_path)
    return output_path


def load_or_train_model(
    model_path: Path | str = DEFAULT_MODEL_PATH,
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
) -> tuple[Pipeline, dict[str, Any]]:
    """Load saved artifact if compatible; otherwise retrain from diabetes.csv."""
    artifact_path = Path(model_path)
    if artifact_path.exists():
        try:
            artifact = joblib.load(artifact_path)
            pipeline = artifact["pipeline"]
            metrics = artifact.get("metrics", {})
            return pipeline, metrics
        except Exception:
            pass

    pipeline, metrics = train_model(dataset_path)
    try:
        save_artifact(pipeline, metrics, artifact_path)
    except OSError:
        pass
    return pipeline, metrics


def main() -> None:
    """Train, save, and print evaluation metrics."""
    pipeline, metrics = train_model()
    saved_path = save_artifact(pipeline, metrics)
    print(f"Saved model artifact to: {saved_path}")
    print(f"Train Accuracy: {metrics['train_accuracy']:.4f}")
    print(f"Test Accuracy:  {metrics['test_accuracy']:.4f}")
    print(f"Test Precision: {metrics['test_precision']:.4f}")
    print(f"Test Recall:    {metrics['test_recall']:.4f}")


if __name__ == "__main__":
    main()

