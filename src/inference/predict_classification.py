"""Predict if a new booking will be canceled, using the saved classification pipeline (no retraining).

Run from the project root:
    python -m src.inference.predict_classification
    python -m src.inference.predict_classification --json docs/sample_booking.json
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.features.selection import CLASSIFICATION_FEATURES
from src.inference.predict_regression import SAMPLE_BOOKING

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "artifacts" / "classification_model.joblib"
INFO_PATH = ROOT / "artifacts" / "classification_model_info.json"
THRESHOLD = 0.5  # probability above this -> "Canceled"


def load_model():
    """Load the saved pipeline (preprocessing + model) and its info."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found. Run: python -m src.classification.final_model")
    info = json.loads(INFO_PATH.read_text()) if INFO_PATH.exists() else {}
    return joblib.load(MODEL_PATH), info


def predict_cancel(booking):
    """Return (probability of cancellation, label, model info) for one booking (a dict)."""
    missing = [c for c in CLASSIFICATION_FEATURES if c not in booking]
    if missing:
        raise ValueError(f"Missing booking fields: {missing}")
    pipeline, info = load_model()
    row = pd.DataFrame([booking])[CLASSIFICATION_FEATURES]
    probability = float(pipeline.predict_proba(row)[0, 1])
    label = "Canceled" if probability >= THRESHOLD else "Not canceled"
    return probability, label, info


def main():
    parser = argparse.ArgumentParser(description="Predict if a new booking will be canceled.")
    parser.add_argument("--json", help="path to a JSON file with the 21 booking fields (20 + ADR)")
    args = parser.parse_args()

    if args.json:
        booking = json.loads(Path(args.json).read_text(encoding="utf-8"))
    else:
        booking = {**SAMPLE_BOOKING, "ADR": 100.0}
        print("No --json given: using the built-in sample booking (ADR = 100).")

    probability, label, info = predict_cancel(booking)
    print(f"Model: {info.get('model', '?')} ({info.get('selection', '')})")
    print(f"Prediction: {label} (cancellation probability {probability:.0%}, threshold {THRESHOLD:.0%})")


if __name__ == "__main__":
    main()
