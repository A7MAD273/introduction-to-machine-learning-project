"""PCA experiment for regression: explained variance, and models with/without PCA (CV on train only)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline

from src.data.split import SEED
from src.preprocessing.pipeline import build_preprocessor
from src.regression.baseline import baseline_models
from src.regression.dataset import get_regression_data

OUTPUTS = Path("outputs")
FIGURES = OUTPUTS / "figures"
VARIANCE_TARGET = 0.95   # keep the components that explain 95% of the variance
CV_FOLDS = 3
SCORING = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}


def explained_variance(X_train):
    """Fit the preprocessor and a full PCA on the training set only; save table and plot."""
    Z = build_preprocessor(X_train).fit_transform(X_train)  # Z = the scaled, one-hot encoded train set
    pca = PCA(random_state=SEED).fit(Z)
    ratio = pca.explained_variance_ratio_
    cum = np.cumsum(ratio)  # cumulative variance: how much the first n components keep together

    table = pd.DataFrame({
        "component": np.arange(1, len(ratio) + 1),
        "explained_variance_ratio": ratio,
        "cumulative_variance": cum,
    }).round(4)
    table.to_csv(OUTPUTS / "regression_pca_variance.csv", index=False)

    counts = {f"{int(t * 100)}%": int(np.searchsorted(cum, t) + 1) for t in (0.90, 0.95, 0.99)}
    n_keep = counts[f"{int(VARIANCE_TARGET * 100)}%"]

    plt.figure(figsize=(6.5, 4.2))
    plt.plot(table["component"], cum, marker="o", markersize=3)
    plt.axhline(VARIANCE_TARGET, color="r", linestyle="--", linewidth=1)
    plt.axvline(n_keep, color="g", linestyle="--", linewidth=1)
    plt.xlabel("Number of principal components")
    plt.ylabel("Cumulative explained variance")
    plt.title(f"PCA: {n_keep} of {Z.shape[1]} components keep {int(VARIANCE_TARGET * 100)}%")
    plt.tight_layout()
    plt.savefig(FIGURES / "regression_pca_variance.png", dpi=130)
    plt.close()

    print(f"Columns after preprocessing: {Z.shape[1]}")
    print("Components needed:", counts)
    print(f"First 3 components explain: {ratio[:3].round(3).tolist()}")
    return Z.shape[1], n_keep


def main():
    X_train, _, y_train, _ = get_regression_data()   # the test set is not touched here
    FIGURES.mkdir(parents=True, exist_ok=True)
    n_cols, n_keep = explained_variance(X_train)

    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    rows = []
    for name, model in baseline_models().items():
        variants = {
            f"original ({n_cols} columns)": [("prep", build_preprocessor(X_train)), ("model", model)],
            f"PCA {int(VARIANCE_TARGET * 100)}% ({n_keep} components)": [
                ("prep", build_preprocessor(X_train)),
                ("pca", PCA(n_components=VARIANCE_TARGET, random_state=SEED)),
                ("model", model),
            ],
        }
        for label, steps in variants.items():
            res = cross_validate(Pipeline(steps), X_train, y_train, cv=cv, scoring=SCORING)
            rows.append({
                "model": name,
                "features": label,
                "cv_mae": -res["test_mae"].mean(),
                "cv_rmse": -res["test_rmse"].mean(),
                "cv_r2": res["test_r2"].mean(),
                "fit_time_sec": res["fit_time"].mean(),
            })
            print(f"done: {name} | {label}")

    table = pd.DataFrame(rows).round(3)
    table.to_csv(OUTPUTS / "regression_pca.csv", index=False)
    print(table.to_string(index=False))
    print("saved: outputs/regression_pca.csv, outputs/regression_pca_variance.csv, figure in outputs/figures/")


if __name__ == "__main__":
    main()
