"""Final evaluation on the test set. Run once, after the model was selected."""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from src.preprocessing.pipeline import build_preprocessor
from src.regression.baseline import baseline_models
from src.regression.dataset import get_regression_data

ARTIFACTS = Path("artifacts")
OUTPUTS = Path("outputs")
FIGURES = OUTPUTS / "figures"
FILE_NAMES = {
    "Ridge": "regression_ridge.joblib",
    "RandomForest": "regression_random_forest.joblib",
    "XGBoost": "regression_xgboost.joblib",
}


def score(y_true, y_pred):
    """MAE = average error in currency per night (easy to explain).
    RMSE = punishes big errors more. R2 = share of the ADR variation the model explains (1 is perfect)."""
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": r2_score(y_true, y_pred),
    }


def main():
    X_train, X_test, y_train, y_test = get_regression_data()
    tuning = pd.read_csv(OUTPUTS / "regression_tuning.csv").set_index("model")
    selected = json.loads((OUTPUTS / "regression_selected.json").read_text(encoding="utf-8"))
    FIGURES.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, file_name in FILE_NAMES.items():
        tuned_pipe = joblib.load(ARTIFACTS / file_name)
        tuned = score(y_test, tuned_pipe.predict(X_test))  # predict only, no training on test

        base_pipe = Pipeline([("prep", build_preprocessor(X_train)),
                              ("model", baseline_models()[name])])
        base_pipe.fit(X_train, y_train)
        base = score(y_test, base_pipe.predict(X_test))

        rows.append({
            "model": name,
            "baseline_test_mae": base["mae"], "tuned_test_mae": tuned["mae"],
            "baseline_test_rmse": base["rmse"], "tuned_test_rmse": tuned["rmse"],
            "baseline_test_r2": base["r2"], "tuned_test_r2": tuned["r2"],
            "tuned_cv_mae": tuning.loc[name, "tuned_cv_mae"],
            "selected": name == selected["selected_model"],
        })

    table = pd.DataFrame(rows).round(3)
    table.to_csv(OUTPUTS / "regression_final_test.csv", index=False)
    print(table.to_string(index=False))

    # Figures for the deployed model
    pipe = joblib.load(selected["artifact"])
    pred = pipe.predict(X_test)
    resid = y_test - pred  # residual = actual - predicted

    plt.figure(figsize=(5.5, 5))
    plt.scatter(y_test, pred, s=4, alpha=0.3)
    lim = [0, max(y_test.max(), pred.max())]
    plt.plot(lim, lim, "r--", linewidth=1)
    plt.xlabel("Actual ADR")
    plt.ylabel("Predicted ADR")
    plt.title(f"{selected['selected_model']}: predicted vs actual (test)")
    plt.tight_layout()
    plt.savefig(FIGURES / "regression_pred_vs_actual.png", dpi=130)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.hist(resid, bins=60)
    plt.xlabel("Residual (actual - predicted)")
    plt.ylabel("Bookings")
    plt.title(f"{selected['selected_model']}: residuals (test)")
    plt.tight_layout()
    plt.savefig(FIGURES / "regression_residuals.png", dpi=130)
    plt.close()

    model = pipe.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        names = pipe.named_steps["prep"].get_feature_names_out()
        top = pd.Series(model.feature_importances_, index=names).nlargest(15)[::-1]
        plt.figure(figsize=(7, 5))
        top.plot(kind="barh")
        plt.title(f"{selected['selected_model']}: top 15 features")
        plt.tight_layout()
        plt.savefig(FIGURES / "regression_feature_importance.png", dpi=130)
        plt.close()

    print("saved: outputs/regression_final_test.csv and 3 figures in outputs/figures/")


if __name__ == "__main__":
    main()
