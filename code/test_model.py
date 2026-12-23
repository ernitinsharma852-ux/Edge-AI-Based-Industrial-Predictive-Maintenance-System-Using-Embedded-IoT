import csv
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "edge_ai_model.pkl"
DATASET_PATH = PROJECT_ROOT / "dataset" / "predict_dataset.csv"
FEATURE_COLUMNS = ["Temperature(C)", "Current(A)", "MQ2_Gas", "Vibration"]
TARGET_COLUMN = "Prediction"
EXPECTED_CLASSES = {"NORMAL", "WARNING", "FAULT"}


def load_sample_readings():
    samples = {}
    with DATASET_PATH.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required_columns = set(FEATURE_COLUMNS + [TARGET_COLUMN])
        missing_columns = required_columns - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                f"Dataset is missing required columns: {sorted(missing_columns)}"
            )

        for row in reader:
            expected_class = row[TARGET_COLUMN].strip().upper()
            if expected_class not in EXPECTED_CLASSES or expected_class in samples:
                continue

            try:
                readings = {
                    column: float(row[column]) for column in FEATURE_COLUMNS
                }
            except (TypeError, ValueError):
                continue

            if all(math.isfinite(value) for value in readings.values()):
                samples[expected_class] = readings

            if samples.keys() >= EXPECTED_CLASSES:
                break

    missing_classes = EXPECTED_CLASSES - samples.keys()
    if missing_classes:
        raise ValueError(
            "Could not find valid dataset samples for: "
            f"{sorted(missing_classes)}"
        )
    return samples


def main():
    try:
        import joblib

        model = joblib.load(MODEL_PATH)
    except Exception as exc:
        print(f"Could not load model from {MODEL_PATH}: {exc}", file=sys.stderr)
        return 1

    try:
        samples = load_sample_readings()
    except (OSError, csv.Error, ValueError, TypeError) as exc:
        print(f"Could not load sample sensor readings: {exc}", file=sys.stderr)
        return 1

    failed = False
    for expected_class, readings in samples.items():
        print(f"\nInput readings (dataset reference: {expected_class}):")
        for name in FEATURE_COLUMNS:
            print(f"  {name}: {readings[name]}")

        try:
            import pandas as pd

            features = pd.DataFrame([readings], columns=FEATURE_COLUMNS)
            prediction = str(model.predict(features)[0]).strip().upper()
            if prediction not in EXPECTED_CLASSES:
                raise ValueError(f"Unexpected predicted class: {prediction!r}")
        except Exception as exc:
            print(f"Prediction failed: {exc}", file=sys.stderr)
            failed = True
            continue

        print(f"Predicted class: {prediction}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
