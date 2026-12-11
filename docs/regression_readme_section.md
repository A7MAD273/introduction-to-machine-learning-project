## Regression (ADR prediction)

Predicts the price per night (ADR) of a paid booking at confirmation time.
Branch: `regression`. Report: `docs/regression_report.md`.

### Run commands (from the repository root, with the virtual environment active)

Run them in this order. Each step reads the output of the previous one.

    python -m pip install -r requirements.txt
    python -m src.regression.dataset          # check the regression data (paid bookings only)
    python -m src.regression.baseline         # 3 models, default settings, 3-fold CV
    python -m src.regression.tune             # RandomizedSearchCV for the 3 models
    python -m src.regression.final_fit        # train tuned models, save pipelines, select the best
    python -m src.regression.evaluate         # one-time test-set evaluation and figures
    python -m src.regression.pca_experiment   # PCA with and without, CV on the training set
    python -m src.inference.predict_regression                                   # predict a built-in sample booking
    python -m src.inference.predict_regression --json docs/sample_booking.json   # predict from a file

### What each step produces

| Step | Output |
|---|---|
| baseline | `outputs/regression_baseline.csv` |
| tune | `outputs/regression_tuning.csv`, `outputs/regression_best_params.json` |
| final_fit | `artifacts/regression_*.joblib`, `outputs/regression_selected.json`, `outputs/regression_final_fit.csv` |
| evaluate | `outputs/regression_final_test.csv`, 3 figures in `outputs/figures/` |
| pca_experiment | `outputs/regression_pca.csv`, `outputs/regression_pca_variance.csv`, 1 figure |
| predict_regression | prints the predicted ADR using the selected model |

### Notes

- Models: Ridge, Random Forest, XGBoost. The deployed model is chosen by the lowest tuned 3-fold CV MAE on the training set (see `outputs/regression_selected.json`).
- The test set is used only by `evaluate`, once, after the model was selected.
- Trained pipelines (`artifacts/*.joblib`) are not stored in the repository. `final_fit` regenerates them in about one minute, and `evaluate` and `predict_regression` need them.
- Random seed is 42 everywhere, so results are reproducible.
