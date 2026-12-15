"""Leakage checks on the feature lists of the three tasks."""

from src.features.selection import (
    CLASSIFICATION_FEATURES,
    CLASSIFICATION_TARGET,
    CLUSTERING_FEATURES,
    LEAKAGE_COLUMNS,
    REGRESSION_FEATURES,
    REGRESSION_TARGET,
)

ALL_LISTS = [REGRESSION_FEATURES, CLASSIFICATION_FEATURES, CLUSTERING_FEATURES]


def test_targets_are_not_inputs():
    assert REGRESSION_TARGET not in REGRESSION_FEATURES
    assert CLASSIFICATION_TARGET not in CLASSIFICATION_FEATURES
    assert CLASSIFICATION_TARGET not in CLUSTERING_FEATURES  # clustering stays unsupervised


def test_no_leakage_column_is_used():
    for features in ALL_LISTS:
        assert not set(features) & set(LEAKAGE_COLUMNS)
        assert "ReservationStatus" not in features


def test_all_features_exist(prepared):
    for features in ALL_LISTS:
        assert set(features) <= set(prepared.columns)
