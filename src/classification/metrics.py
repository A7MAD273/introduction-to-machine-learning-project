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

# Metrics required by the spec, as names sklearn understands. "average_precision" is PR-AUC.
SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}

# The best configuration is chosen by F1 (classes are not balanced, so accuracy is misleading).
TUNING_METRIC = "f1"

# Same 5 folds for every model, so the comparison is fair.
# Stratified = each fold keeps the ~30% canceled share.
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def test_scores(y_true, y_pred, y_prob):
    """All required metrics on the test set.
    ROC-AUC and PR-AUC use the probabilities (y_prob), not the 0/1 labels."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
    }
