"""The three classification models in one place, and how a model is put in a Pipeline.

Each model has its own file (baseline settings + the grid that GridSearchCV tries).
"""

import ast
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

from src.classification import logistic_regression, random_forest, xgboost_model
from src.data.split import SEED
from src.preprocessing.pipeline import build_preprocessor

TABLES_DIR = Path(__file__).resolve().parents[2] / "outputs" / "tables"
MODEL_FILES = [logistic_regression, random_forest, xgboost_model]

# name -> untuned model, and name -> grid of values to try
BASELINE_MODELS = {m.NAME: m.BASELINE for m in MODEL_FILES}
PARAM_GRIDS = {m.NAME: m.PARAM_GRID for m in MODEL_FILES}

# Keep enough principal components to explain 95% of the variance.
PCA_VARIANCE = 0.95


def build_pipeline(model, X_train, reduction="original"):
    """Preprocessing -> (PCA or LDA or nothing) -> model.

    Everything is inside one Pipeline, so in cross-validation the scaler, the
    encoder and PCA/LDA are fitted on the training folds only.
    """
    steps = [("prep", build_preprocessor(X_train))]
    if reduction == "pca":
        steps.append(("reduce", PCA(n_components=PCA_VARIANCE, random_state=SEED)))
    elif reduction == "lda":
        # 2 classes -> LDA gives at most 1 component.
        steps.append(("reduce", LinearDiscriminantAnalysis(n_components=1)))
    steps.append(("model", model))
    return Pipeline(steps)


def tuned_models():
    """The three models with the best settings found by GridSearchCV (saved by tune.py)."""
    tuned = pd.read_csv(TABLES_DIR / "classification_tuned_cv.csv")
    models = {}
    for _, row in tuned.iterrows():
        params = ast.literal_eval(row["best_params"])  # the CSV stores the dict as text -> back to a dict
        models[row["model"]] = clone(BASELINE_MODELS[row["model"]]).set_params(**params)
    return models
