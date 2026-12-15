"""Data loading, cleaning and the train/test split."""

import pytest

from src.data.load_data import EXPECTED_SHAPE, load_raw_data
from src.data.split import TEST_SIZE, split_data


def test_raw_data_is_h2():
    df = load_raw_data()
    assert df.shape == EXPECTED_SHAPE  # 79,330 bookings x 31 columns (City Hotel only)
    assert "IsCanceled" in df.columns and "ADR" in df.columns


def test_cleaning_removes_duplicates_and_invalid_rows(prepared):
    assert not prepared.duplicated().any()
    guests = prepared["Adults"] + prepared["Children"].fillna(0) + prepared["Babies"]
    nights = prepared["StaysInWeekendNights"] + prepared["StaysInWeekNights"]
    assert (guests > 0).all() and (nights > 0).all() and (prepared["ADR"] <= 1000).all()


def test_split_is_stratified_and_reproducible(prepared):
    train, test = split_data(prepared, stratify_col="IsCanceled")
    assert len(test) / len(prepared) == pytest.approx(TEST_SIZE, abs=0.001)
    assert abs(train["IsCanceled"].mean() - test["IsCanceled"].mean()) < 0.005
    train2, _ = split_data(prepared, stratify_col="IsCanceled")
    assert train.equals(train2)  # same seed -> same split

