"""Inference loads the saved pipelines (skipped until they are created, see README step 1)."""

# Automated tests to verify that our saved inference pipelines (regression & classification)
# can load properly and return sensible predictions on a sample booking.
import json
from pathlib import Path

import pytest

# Find the project root directory (one level up from this tests/ folder)
ROOT = Path(__file__).resolve().parents[1]
# Load a single sample booking from JSON to use as test input for both models
SAMPLE = json.loads((ROOT / "docs" / "sample_booking.json").read_text(encoding="utf-8"))


# --- Test 1: Regression Inference (Predicting ADR / Price) ---
# Automatically skip this test if the saved regression model file doesn't exist yet
@pytest.mark.skipif(not (ROOT / "artifacts" / "regression_xgboost.joblib").exists(),
                    reason="run: python -m src.regression.final_fit")
def test_regression_prediction(monkeypatch):
    # Temporarily switch the working directory to ROOT so relative paths inside predict_adr work
    monkeypatch.chdir(ROOT)
    from src.inference.predict_regression import predict_adr
    # Run prediction on the sample booking
    price, selected = predict_adr(SAMPLE)
    # Sanity check: predicted nightly price (ADR) must be realistic (between 0 and 1000)
    assert 0 < price < 1000
    # Verify that metadata includes the name of the selected model
    assert selected["selected_model"]


# --- Test 2: Classification Inference (Predicting Cancellation) ---
# Automatically skip this test if the saved classification pipeline doesn't exist yet
@pytest.mark.skipif(not (ROOT / "artifacts" / "classification_model.joblib").exists(),
                    reason="run: python -m src.classification.final_model")
def test_classification_prediction():
    from src.inference.predict_classification import predict_cancel
    # Run prediction on the sample booking (ignoring the 3rd return value `info` with _)
    probability, label, _ = predict_cancel(SAMPLE)
    # Sanity check: probability must be a valid number between 0 and 1
    assert 0 <= probability <= 1
    # Sanity check: final label must be one of the two expected strings
    assert label in {"Canceled", "Not canceled"}