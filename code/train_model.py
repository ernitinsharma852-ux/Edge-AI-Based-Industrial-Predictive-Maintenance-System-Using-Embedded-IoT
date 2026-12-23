import math
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "dataset" / "predict_dataset.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "edge_ai_model.pkl"
FEATURE_COLUMNS = ["Temperature(C)", "Current(A)", "MQ2_Gas", "Vibration"]
TARGET_COLUMN = "Prediction"
EXPECTED_CLASSES = {"NORMAL", "WARNING", "FAULT"}


def main():
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    data = pd.read_csv(DATASET_PATH)
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [column for column in required_columns if column not in data]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    data = data[required_columns].copy()
    for column in FEATURE_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data[TARGET_COLUMN] = (
        data[TARGET_COLUMN].astype("string").str.strip().str.upper()
    )

    valid_rows = data[required_columns].notna().all(axis=1)
    valid_rows &= data[TARGET_COLUMN].ne("")
    for column in FEATURE_COLUMNS:
        valid_rows &= data[column].map(math.isfinite)
    dropped_rows = int((~valid_rows).sum())
    if dropped_rows:
        print(f"Skipping {dropped_rows} rows with missing or invalid values.")
    data = data.loc[valid_rows]
    if data.empty:
        raise ValueError("No complete, valid training rows remain in the dataset.")

    features = data[FEATURE_COLUMNS]
    targets = data[TARGET_COLUMN].astype(str)
    class_counts = targets.value_counts()
    unexpected_classes = set(class_counts.index) - EXPECTED_CLASSES
    missing_classes = EXPECTED_CLASSES - set(class_counts.index)
    if unexpected_classes or missing_classes:
        raise ValueError(
            "Training data must contain exactly the expected target classes. "
            f"Unexpected: {sorted(unexpected_classes)}; missing: {sorted(missing_classes)}."
        )
    if class_counts.min() < 2:
        raise ValueError("Each target class needs two or more rows.")

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        targets,
        test_size=0.2,
        random_state=42,
        stratify=targets,
    )

    model = DecisionTreeClassifier(random_state=42)
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    labels = model.classes_.tolist()
    print(f"Training rows: {len(x_train)}")
    print(f"Test rows: {len(x_test)}")
    print(f"Target classes: {labels}")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(
        "Weighted precision: "
        f"{precision_score(y_test, predictions, average='weighted', zero_division=0):.4f}"
    )
    print(
        "Weighted recall: "
        f"{recall_score(y_test, predictions, average='weighted', zero_division=0):.4f}"
    )
    print(
        "Weighted F1-score: "
        f"{f1_score(y_test, predictions, average='weighted', zero_division=0):.4f}"
    )
    print("\nPer-class metrics:")
    print(
        classification_report(
            y_test, predictions, labels=labels, zero_division=0
        )
    )
    print("Confusion matrix (rows=true, columns=predicted; class order shown above):")
    print(confusion_matrix(y_test, predictions, labels=labels))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
