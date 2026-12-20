"""Classification metrics and the cross-validation folds.

accuracy   share of bookings predicted correctly (misleading when classes are unbalanced)
precision  of the bookings we called canceled, how many really were
recall     of the canceled bookings, how many we found
f1         balance of precision and recall (our main metric)
roc_auc    how well the probabilities rank canceled above not canceled (0.5 = random)
pr_auc     area under the precision-recall curve, focuses on the canceled class
"""

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from src.data.split import SEED

# All 6 metrics computed during CV; sklearn uses "average_precision" for PR-AUC
SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}

# Primary metric for model selection: F1 balances precision & recall on imbalanced data (~30% canceled)
TUNING_METRIC = "f1"

# 5-fold CV balances speed and reliability; Stratified keeps the ~30% canceled ratio in every fold
# shuffle=True avoids order bias (e.g., date sorting), and SEED ensures all models share the exact same folds
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def test_scores(y_true, y_pred, y_prob):
    """Compute all 6 metrics on the final test set."""
    return {
        # Threshold-dependent metrics (evaluated on final 0/1 class predictions)
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        # Threshold-independent metrics (evaluated on continuous cancellation probabilities)
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
    }