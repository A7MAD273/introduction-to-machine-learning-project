"""Classification data: predict IsCanceled (will the booking be canceled?)."""

from src.data.split import split_data
from src.features.selection import CLASSIFICATION_FEATURES, CLASSIFICATION_TARGET
from src.preprocessing.pipeline import load_prepared_data


def get_classification_data():
    """Return X_train, X_test, y_train, y_test for the cancellation task.

    Same cleaning and the same 80/20 split (seed 42, stratified on IsCanceled)
    as the other tasks, so every classification script sees the same rows.
    """
    df = load_prepared_data()
    train, test = split_data(df, stratify_col=CLASSIFICATION_TARGET)
    X_train, y_train = train[CLASSIFICATION_FEATURES], train[CLASSIFICATION_TARGET]
    X_test, y_test = test[CLASSIFICATION_FEATURES], test[CLASSIFICATION_TARGET]
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_classification_data()
    print("X_train:", X_train.shape, "| X_test:", X_test.shape)
    print(f"Canceled: train {y_train.mean():.1%}, test {y_test.mean():.1%}")
