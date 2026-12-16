"""Regression baseline: 3 models with default settings, evaluated by 3-fold CV on train only."""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.data.split import SEED
from src.preprocessing.pipeline import build_preprocessor
from src.regression.dataset import get_regression_data

OUT_PATH = Path("outputs") / "regression_baseline.csv"


def baseline_models():
    """Default (untuned) configuration of each model."""
    return {
        # Ridge = linear regression + L2 penalty (alpha) that keeps the weights small
        "Ridge": Ridge(),
        # Random Forest = many deep trees on random samples, prediction = their average
        "RandomForest": RandomForestRegressor(random_state=SEED, n_jobs=-1),
        # XGBoost = trees built one after another, each one fixes the errors of the previous ones
        # n_jobs=-1 = use all CPU cores
        "XGBoost": XGBRegressor(random_state=SEED, n_jobs=-1),
    }


def main():
    X_train, _, y_train, _ = get_regression_data()  # the test set is not touched here
    # 3-fold CV: train on 2/3 of the training set, score on the other 1/3, 3 times.
    # 3 folds (not 5) because the tree models are slow on ~50,000 rows.
    cv = KFold(n_splits=3, shuffle=True, random_state=SEED)
    # sklearn always maximizes a score, so errors are given as negative numbers
    # ("neg_..."); we flip the sign back below.
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    rows = []
    for name, model in baseline_models().items():
        pipe = Pipeline([("prep", build_preprocessor(X_train)), ("model", model)])
        # Fits the whole pipeline (preprocessing + model) on each training fold and
        # scores it on the held-out fold, so the scaler never sees the scored rows.
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
        rows.append({
            "model": name,
            "cv_mae": -res["test_mae"].mean(),
            "cv_rmse": -res["test_rmse"].mean(),
            "cv_r2": res["test_r2"].mean(),
            "fit_time_sec": res["fit_time"].mean(),
        })
        print(f"done: {name}")

    table = pd.DataFrame(rows).round(3)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_PATH, index=False)
    print(table.to_string(index=False))
    print("saved:", OUT_PATH)


if __name__ == "__main__":
    main()
