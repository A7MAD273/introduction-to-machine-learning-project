"""Leakage checks on the feature lists of the three tasks."""

# Automated tests to prevent "data leakage" (accidentally giving the model
# the answer or future information during training) across all 3 ML tasks.
from src.features.selection import (
    CLASSIFICATION_FEATURES,
    CLASSIFICATION_TARGET,
    CLUSTERING_FEATURES,
    LEAKAGE_COLUMNS,
    REGRESSION_FEATURES,
    REGRESSION_TARGET,
)

# Group all three feature lists together so we can loop over them cleanly
ALL_LISTS = [REGRESSION_FEATURES, CLASSIFICATION_FEATURES, CLUSTERING_FEATURES]


# --- Test 1: Targets Are Never Inputs ---
# Ensures none of the models are accidentally given the target column they are trying to predict.
def test_targets_are_not_inputs():
    # ADR (price) must not be an input feature for the Regression model
    assert REGRESSION_TARGET not in REGRESSION_FEATURES
    # IsCanceled must not be an input feature for the Classification model
    assert CLASSIFICATION_TARGET not in CLASSIFICATION_FEATURES
    # IsCanceled must not be used in Clustering so it remains purely unsupervised
    assert CLASSIFICATION_TARGET not in CLUSTERING_FEATURES  # clustering stays unsupervised


# --- Test 2: No Leakage Columns Used ---
# Ensures no post-booking / future-revealing columns (like ReservationStatus) sneak into any feature list.
def test_no_leakage_column_is_used():
    for features in ALL_LISTS:
        # Check that the intersection (&) between each feature list and LEAKAGE_COLUMNS is empty
        assert not set(features) & set(LEAKAGE_COLUMNS)
        # Extra explicit check: ReservationStatus directly reveals if a booking was canceled
        assert "ReservationStatus" not in features


# --- Test 3: All Features Actually Exist ---
# Ensures there are no typos in our feature lists by checking every listed column exists in the cleaned dataset.
def test_all_features_exist(prepared):
    for features in ALL_LISTS:
        # Check that each feature list is a subset (<=) of the actual columns in the prepared DataFrame
        assert set(features) <= set(prepared.columns)