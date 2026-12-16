"""Random Forest.

1. Take a random sample of the training rows (with replacement).
2. Grow a decision tree on it; at each split only a random subset of the features is tried.
3. Repeat for n_estimators trees.
4. Prediction = the vote of all trees (probability = share of trees that say "Canceled").
Many different trees averaged together overfit less than one deep tree.
"""

from sklearn.ensemble import RandomForestClassifier

from src.data.split import SEED

NAME = "random_forest"

# Baseline = default settings (only the seed is fixed). n_jobs=-1 = use all CPU cores.
BASELINE = RandomForestClassifier(random_state=SEED, n_jobs=-1)

# Values tried by GridSearchCV. "model__" points to the model step of the Pipeline.
PARAM_GRID = {
    "model__n_estimators": [300],             # number of trees (more = more stable, slower)
    "model__max_depth": [None, 20],           # None = grow until leaves are pure (can overfit)
    "model__min_samples_leaf": [1, 3, 5],     # bigger leaves = smoother trees, less overfit
    "model__max_features": ["sqrt", 0.5],     # features tried at each split: fewer = more different trees
    "model__class_weight": [None, "balanced"],  # "balanced" = more weight to the canceled class
}
