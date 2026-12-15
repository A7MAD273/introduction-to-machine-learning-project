"""The shared preprocessing pipeline is fitted on train only and leaves no missing values."""

import numpy as np
import pandas as pd

from src.data.split import split_data
from src.features.selection import CLASSIFICATION_FEATURES, REGRESSION_FEATURES
from src.preprocessing.pipeline import build_preprocessor


def test_no_missing_values_after_preprocessing(prepared):
    train, test = split_data(prepared, stratify_col="IsCanceled")
    for features in [REGRESSION_FEATURES, CLASSIFICATION_FEATURES]:
        prep = build_preprocessor(train[features])
        X_train = prep.fit_transform(train[features])
        X_test = prep.transform(test[features])
        assert not np.isnan(X_train).any() and not np.isnan(X_test).any()
        assert X_train.shape[1] == X_test.shape[1]


def test_unknown_category_does_not_crash(prepared):
    train, _ = split_data(prepared, stratify_col="IsCanceled")
    X = train[REGRESSION_FEATURES]
    prep = build_preprocessor(X).fit(X)
    row = X.iloc[[0]].copy()
    row["Agent"] = "an agent never seen in training"
    out = prep.transform(row)
    assert out.shape == (1, prep.transform(X.iloc[[0]]).shape[1])
