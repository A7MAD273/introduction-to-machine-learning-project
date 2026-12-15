"""Inference loads the saved pipelines (skipped until they are created, see README step 1)."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = json.loads((ROOT / "docs" / "sample_booking.json").read_text(encoding="utf-8"))


@pytest.mark.skipif(not (ROOT / "artifacts" / "regression_xgboost.joblib").exists(),
                    reason="run: python -m src.regression.final_fit")
def test_regression_prediction(monkeypatch):
    monkeypatch.chdir(ROOT)
    from src.inference.predict_regression import predict_adr
    price, selected = predict_adr(SAMPLE)
    assert 0 < price < 1000
    assert selected["selected_model"]


@pytest.mark.skipif(not (ROOT / "artifacts" / "classification_model.joblib").exists(),
                    reason="run: python -m src.classification.final_model")
def test_classification_prediction():
    from src.inference.predict_classification import predict_cancel
    probability, label, _ = predict_cancel(SAMPLE)
    assert 0 <= probability <= 1
    assert label in {"Canceled", "Not canceled"}
