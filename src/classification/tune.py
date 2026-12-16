"""Step 1 of classification: baselines and tuning (cross-validation on the train set only).

1. Each model with default settings -> 5-fold CV scores.
2. GridSearchCV for each model -> best settings by F1.
Next: pca_lda.py (step 2), final_model.py (step 3).
"""

import time

import pandas as pd
from sklearn.model_selection import GridSearchCV, cross_validate

from src.classification.data import get_classification_data
from src.classification.metrics import CV, SCORING, TUNING_METRIC
from src.classification.models import BASELINE_MODELS, PARAM_GRIDS, TABLES_DIR, build_pipeline


def cv_scores(model, X_train, y_train):
    """5-fold CV on the train set. Return the mean of each metric and the time."""
    start = time.time()
    scores = cross_validate(build_pipeline(model, X_train), X_train, y_train, cv=CV, scoring=SCORING)
    row = {name: scores[f"test_{name}"].mean() for name in SCORING}
    row["time_sec"] = time.time() - start
    return row


def tune(name, X_train, y_train):
    """GridSearchCV on the train set (same 5 folds). Return the fitted search."""
    search = GridSearchCV(
        build_pipeline(BASELINE_MODELS[name], X_train),
        PARAM_GRIDS[name],
        scoring=SCORING,
        refit=TUNING_METRIC,
        cv=CV,
        n_jobs=-1,
    )
    # Tries every combination in the grid with 5-fold CV, then (refit) trains the
    # combination with the best F1 again on the whole train set.
    search.fit(X_train, y_train)
    return search


def tuned_scores(search):
    """CV metrics of the best configuration, taken from the search results."""
    best = search.best_index_
    results = search.cv_results_
    row = {name: results[f"mean_test_{name}"][best] for name in SCORING}
    params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    row["best_params"] = str(params)
    return row


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 120)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    X_train, _, y_train, _ = get_classification_data()  # the test set is not touched here

    # Step 1: baselines
    rows = []
    for name, model in BASELINE_MODELS.items():
        print("Training", name, "...")
        rows.append({"model": name, "config": "baseline", **cv_scores(model, X_train, y_train)})

    table = pd.DataFrame(rows).round(4)
    table.to_csv(TABLES_DIR / "classification_baseline_cv.csv", index=False)
    print(table.to_string(index=False))
    print("Saved -> outputs/tables/classification_baseline_cv.csv")

    # Step 2: tuning
    rows = []
    for name in BASELINE_MODELS:
        print("Tuning", name, "...")
        start = time.time()
        search = tune(name, X_train, y_train)
        row = tuned_scores(search)
        row["time_sec"] = time.time() - start
        rows.append({"model": name, "config": "tuned", **row})

    table = pd.DataFrame(rows).round(4)
    table.to_csv(TABLES_DIR / "classification_tuned_cv.csv", index=False)
    print(table.to_string(index=False))
    print("Saved -> outputs/tables/classification_tuned_cv.csv")
