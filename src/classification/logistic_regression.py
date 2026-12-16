"""Logistic Regression.

1. Compute a weighted sum of the features: z = w1*x1 + w2*x2 + ... + b
2. Squash it into a probability with the sigmoid: p = 1 / (1 + e^-z)
3. p >= 0.5 -> "Canceled"
4. Training finds the weights w that make the log-loss on the training data smallest.
"""

from sklearn.linear_model import LogisticRegression

from src.data.split import SEED

NAME = "logistic_regression"

# Baseline = default settings (only the seed is fixed).
# max_iter=1000: the default 100 steps are not always enough for the solver to converge
BASELINE = LogisticRegression(max_iter=1000, random_state=SEED)

# Values tried by GridSearchCV. "model__" points to the model step of the Pipeline.
PARAM_GRID = {
    # C = 1 / regularization strength. Small C = strong penalty, simpler model;
    # big C = weak penalty, fits the training data more closely (can overfit).
    "model__C": [0.01, 0.1, 1, 10],
    # "balanced" gives the canceled class (30%) more weight, which raises recall.
    "model__class_weight": [None, "balanced"],
}
