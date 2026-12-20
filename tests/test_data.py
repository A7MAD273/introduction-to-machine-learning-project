"""Data loading, cleaning and the train/test split."""

# Automated unit tests (using pytest) to verify that data loading, cleaning,
# and train/test splitting always work as expected.
import pytest

from src.data.load_data import EXPECTED_SHAPE, load_raw_data
from src.data.split import TEST_SIZE, split_data


# --- Test 1: Raw Data Loading ---
# Verifies we loaded the exact right dataset (H2 = City Hotel) with both target columns present.
def test_raw_data_is_h2():
    df = load_raw_data()
    # Check exact row and column count (79,330 x 31)
    assert df.shape == EXPECTED_SHAPE  # 79,330 bookings x 31 columns (City Hotel only)
    # Check that our two target columns exist: IsCanceled (classification) and ADR (regression)
    assert "IsCanceled" in df.columns and "ADR" in df.columns


# --- Test 2: Data Cleaning ---
# "prepared" is a pytest fixture (the dataset after running our cleaning function).
# Verifies that duplicates, impossible bookings, and extreme price outliers were removed.
def test_cleaning_removes_duplicates_and_invalid_rows(prepared):
    # Ensure zero duplicate rows remain
    assert not prepared.duplicated().any()
    # Calculate total guests per booking (treating missing Children as 0)
    guests = prepared["Adults"] + prepared["Children"].fillna(0) + prepared["Babies"]
    # Calculate total nights stayed per booking
    nights = prepared["StaysInWeekendNights"] + prepared["StaysInWeekNights"]
    # Every booking must have at least 1 guest, at least 1 night, and ADR <= 1000 (no extreme outliers)
    assert (guests > 0).all() and (nights > 0).all() and (prepared["ADR"] <= 1000).all()


# --- Test 3: Train/Test Split ---
# Verifies the split ratio, stratification (balanced classes), and reproducibility (fixed seed).
def test_split_is_stratified_and_reproducible(prepared):
    train, test = split_data(prepared, stratify_col="IsCanceled")
    # Check that the test set size matches TEST_SIZE (allowing a tiny 0.001 rounding tolerance)
    assert len(test) / len(prepared) == pytest.approx(TEST_SIZE, abs=0.001)
    # Check stratification: cancellation rate in train and test must be almost identical (diff < 0.5%)
    assert abs(train["IsCanceled"].mean() - test["IsCanceled"].mean()) < 0.005
    # Run the split a second time and confirm we get the exact same rows (reproducibility)
    train2, _ = split_data(prepared, stratify_col="IsCanceled")
    assert train.equals(train2)  # same seed -> same split