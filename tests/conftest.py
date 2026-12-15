"""Shared test data: H2.csv is loaded and cleaned once for all tests."""

import pytest

from src.preprocessing.pipeline import load_prepared_data


@pytest.fixture(scope="session")
def prepared():
    return load_prepared_data()
