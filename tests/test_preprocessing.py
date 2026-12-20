"""The shared preprocessing pipeline is fitted on train only and leaves no missing values."""

# Automated tests to verify that our preprocessing pipeline:
# 1. Handles missing values properly without leaking test data.
# 2. Doesn't crash if it sees a brand-new category at prediction time.
import numpy as np
import pandas as pd

from src.data.split import split_data
from src.features.selection import CLASSIFICATION_FEATURES, REGRESSION_FEATURES
from src.preprocessing.pipeline import build_preprocessor


# --- Test 1: No Missing Values & Consistent Columns ---
# Verifies that fitting on train only and transforming both train and test
# removes all NaNs and produces the exact same number of columns.
def test_no_missing_values_after_preprocessing(prepared):
    # Split data first so preprocessing is only fitted on the training set (prevents leakage)
    train, test = split_data(prepared, stratify_col="IsCanceled")
    # Run the same check for both Regression and Classification feature sets
    for features in [REGRESSION_FEATURES, CLASSIFICATION_FEATURES]:
        prep = build_preprocessor(train[features])
        # Fit + transform on train; transform ONLY on test (using train's stats/categories)
        X_train = prep.fit_transform(train[features])
        X_test = prep.transform(test[features])
        # Confirm zero NaN (missing) values remain in either matrix
        assert not np.isnan(X_train).any() and not np.isnan(X_test).any()
        # Confirm train and test have the exact same number of columns after one-hot encoding
        assert X_train.shape[1] == X_test.shape[1]


# --- Test 2: Handling Unseen Categories Safely ---
# Verifies that if a new booking has a category never seen during training
# (e.g., a new travel agent), the pipeline ignores it gracefully instead of crashing.
def test_unknown_category_does_not_crash(prepared):
    train, _ = split_data(prepared, stratify_col="IsCanceled")
    X = train[REGRESSION_FEATURES]
    # Fit the preprocessor on the training data
    prep = build_preprocessor(X).fit(X)
    # Grab 1 real row and overwrite its "Agent" with a fake, never-before-seen value
    row = X.iloc[[0]].copy()
    row["Agent"] = "an agent never seen in training"
    # Transform the modified row (should succeed without raising an error)
    out = prep.transform(row)
    # Verify the output still has 1 row and the exact same number of columns as a normal row
    assert out.shape == (1, prep.transform(X.iloc[[0]]).shape[1])