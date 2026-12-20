"""Step 3 of classification: choose the deployed model, test it once, and save it.

Selection rule: the tuned model with the highest mean CV F1
(outputs/tables/classification_tuned_cv.csv), using the original features
(they beat PCA and LDA in outputs/tables/classification_pca_lda_cv.csv).
The test set is used here only, once, after everything was chosen on CV.

Run src.classification.tune first.
"""

import json
from pathlib import Path

import joblib  # Serializes the trained pipeline to disk for deployment
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend to save figures directly without opening a GUI window
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    confusion_matrix,
)

from src.classification.data import get_classification_data
from src.classification.metrics import test_scores
from src.classification.models import TABLES_DIR, build_pipeline, tuned_models
from src.features.selection import CLASSIFICATION_FEATURES

# Paths for saving evaluation plots and final model artifacts
ROOT = Path(__file__).resolve().parents[2]
FIGURES_DIR = ROOT / "outputs" / "figures"
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "classification_model.joblib"
INFO_PATH = ARTIFACTS_DIR / "classification_model_info.json"

# F1-score is used over accuracy because it balances Precision and Recall on imbalanced cancellation data
SELECTION_METRIC = "f1"


def choose_model():
    """Return the name of the tuned model with the best CV F1."""
    # Load 5-fold cross-validation results from the tuning step and select the highest-scoring model
    tuned = pd.read_csv(TABLES_DIR / "classification_tuned_cv.csv")
    best = tuned.sort_values(SELECTION_METRIC, ascending=False).iloc[0]
    return best["model"], tuned


def save_plots(name, y_true, y_pred, y_prob):
    """Confusion matrix, ROC curve and precision-recall curve on the test set."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # Confusion matrix: breaks down exact TP, TN, FP, and FN counts
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["Not canceled", "Canceled"], cmap="Blues", ax=axes[0]
    )
    axes[0].set_title("Confusion matrix")

    # ROC curve: evaluates TPR vs FPR across all thresholds; dashed line is a random classifier (AUC = 0.5)
    RocCurveDisplay.from_predictions(y_true, y_prob, ax=axes[1])
    axes[1].plot([0, 1], [0, 1], color="gray", ls="--")
    axes[1].set_title("ROC curve")

    # Precision-Recall curve: highlights performance on the positive (canceled) class
    PrecisionRecallDisplay.from_predictions(y_true, y_prob, ax=axes[2])
    axes[2].set_title("Precision-recall curve")

    fig.suptitle(f"Final classification model on the test set: {name}")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "classification_test_results.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    X_train, X_test, y_train, y_test = get_classification_data()
    name, tuned = choose_model()
    print("Selected model:", name, f"(highest CV {SELECTION_METRIC})")

    # Refit on 100% of X_train using original features (which outperformed PCA and LDA in earlier CV)
    # This gives the final model the maximum amount of training data before final evaluation
    pipeline = build_pipeline(tuned_models()[name], X_train, "original")
    pipeline.fit(X_train, y_train)

    # Evaluate on the held-out test set exactly once to prevent data leakage and get an unbiased estimate
    y_pred = pipeline.predict(X_test)
    # Column 1 holds the predicted probability of the positive class ("Canceled") for ROC and PR curves
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    scores = test_scores(y_test, y_pred, y_prob)
    cv_row = tuned[tuned["model"] == name].iloc[0]

    # Compare CV and test scores side-by-side to verify generalization and check for overfitting
    table = pd.DataFrame([
        {"model": name, "set": "cv (train)", **{m: cv_row[m] for m in scores}},
        {"model": name, "set": "test", **scores},
    ]).round(4)
    table.to_csv(TABLES_DIR / "classification_test_results.csv", index=False)
    print(table.to_string(index=False))
    print("Confusion matrix (rows = true, columns = predicted):")
    print(confusion_matrix(y_test, y_pred))
    print("Saved -> outputs/tables/classification_test_results.csv")

    save_plots(name, y_test, y_pred, y_prob)
    print("Saved -> outputs/figures/classification_test_results.png")

    # Save the entire pipeline (preprocessing + model) so new raw data gets identical transformations at inference
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    # Export model metadata, hyperparameters, features, and final scores for reproducibility and tracking
    info = {
        "model": name,
        "selection": f"highest mean 5-fold CV {SELECTION_METRIC} among tuned models",
        "params": cv_row["best_params"],
        "features": CLASSIFICATION_FEATURES,
        "test_scores": {m: round(v, 4) for m, v in scores.items()},
    }
    INFO_PATH.write_text(json.dumps(info, indent=2))
    print("Saved -> artifacts/classification_model.joblib")
    print("Saved -> artifacts/classification_model_info.json")