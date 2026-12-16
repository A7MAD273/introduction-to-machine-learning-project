"""XGBoost (gradient boosting).

1. Start with the same guess for every booking.
2. Grow a small tree that predicts the errors of the current model.
3. Add that tree to the model, multiplied by learning_rate (a small step).
4. Repeat for n_estimators trees: each new tree fixes what the previous ones got wrong.

(The file is not called xgboost.py, so it does not hide the xgboost library.)
"""

from xgboost import XGBClassifier

from src.data.split import SEED

NAME = "xgboost"

# Baseline = default settings (only the seed is fixed).
# eval_metric="logloss": the loss XGBoost reports while training (binary classification)
BASELINE = XGBClassifier(random_state=SEED, n_jobs=-1, eval_metric="logloss")

# Values tried by GridSearchCV. "model__" points to the model step of the Pipeline.
PARAM_GRID = {
    "model__n_estimators": [300, 600],    # number of boosting rounds (trees)
    "model__max_depth": [4, 6, 8],        # depth of each tree
    "model__learning_rate": [0.05, 0.1],  # step size of each tree: smaller = needs more trees, overfits less
    "model__subsample": [0.8, 1.0],       # share of rows used per tree
    # scale_pos_weight 2.3 = not canceled / canceled (70 / 30): more weight to the canceled class
    "model__scale_pos_weight": [1, 2.3],
}
