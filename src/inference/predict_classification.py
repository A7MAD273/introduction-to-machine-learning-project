"""Predict if a new booking will be canceled, using the saved classification pipeline (no retraining).

Run from the project root:
    python -m src.inference.predict_classification
    python -m src.inference.predict_classification --json docs/sample_booking.json
"""

# --- Imports ---
import argparse  # To accept command-line arguments like --json
import json      # To read JSON files
from pathlib import Path  # For clean, cross-platform file paths

import joblib    # To load the saved model file (.joblib)
import pandas as pd  # To convert the booking dict into a DataFrame for the model

# Load the list of 21 required features and a built-in sample booking for testing
from src.features.selection import CLASSIFICATION_FEATURES
from src.inference.predict_regression import SAMPLE_BOOKING
from src.inference.validate import InvalidBooking, read_booking, valid_booking

# --- Paths & Constants ---
# Find the project root directory so paths work regardless of where the script is run
ROOT = Path(__file__).resolve().parents[2]
# Path to the single file holding both the preprocessing steps and the trained model
MODEL_PATH = ROOT / "artifacts" / "classification_model.joblib"
# Path to the metadata file (model name, how it was selected, etc.)
INFO_PATH = ROOT / "artifacts" / "classification_model_info.json"
# Decision boundary: 50% or higher means "Canceled", otherwise "Not canceled"
THRESHOLD = 0.5  # probability above this -> "Canceled"


def load_model():
    """Load the saved pipeline (preprocessing + model) and its info."""
    # If the model hasn't been trained/saved yet, raise a clear error telling the user how to run training
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found. Run: python -m src.classification.final_model")
    # Load model metadata if it exists; otherwise return an empty dict
    info = json.loads(INFO_PATH.read_text()) if INFO_PATH.exists() else {}
    # Load and return the full pipeline (preprocessing + model) along with its metadata
    return joblib.load(MODEL_PATH), info


def predict_cancel(booking):
    """Return (probability of cancellation, label, model info) for one booking (a dict)."""
    # 1. Stop here if a field is missing or the booking is impossible (raises InvalidBooking)
    booking, warnings = valid_booking(booking, CLASSIFICATION_FEATURES)
    for warning in warnings:
        print("Warning:", warning)
    # 2. Load the saved pipeline and model info
    pipeline, info = load_model()
    # 3. Convert the raw booking into a 1-row DataFrame with the exact column order used in training
    row = pd.DataFrame([booking])[CLASSIFICATION_FEATURES]
    # 4. Key line: the pipeline automatically preprocesses the raw row, then predicts.
    # [0, 1] selects row 0 (our single booking) and class 1 ("Canceled") probability
    probability = float(pipeline.predict_proba(row)[0, 1])
    # 5. Convert the probability into a final label using the threshold (0.5)
    label = "Canceled" if probability >= THRESHOLD else "Not canceled"
    return probability, label, info


def main():
    # Set up the CLI parser to accept an optional --json file path
    parser = argparse.ArgumentParser(description="Predict if a new booking will be canceled.")
    parser.add_argument("--json", help="path to a JSON file with the 21 booking fields (20 + ADR)")
    args = parser.parse_args()

    # Read the booking from the JSON file if provided; otherwise use the built-in sample with ADR = 100
    if args.json:
        booking = read_booking(args.json)
    else:
        booking = {**SAMPLE_BOOKING, "ADR": 100.0}
        print("No --json given: using the built-in sample booking (ADR = 100).")

    # Run prediction and display the model info, final label, and probability
    probability, label, info = predict_cancel(booking)
    print(f"Model: {info.get('model', '?')} ({info.get('selection', '')})")
    print(f"Prediction: {label} (cancellation probability {probability:.0%}, threshold {THRESHOLD:.0%})")


# Only run main() when this file is executed directly from the terminal
if __name__ == "__main__":
    try:
        main()
    except InvalidBooking as error:
        raise SystemExit(str(error))
