"""Classification data: predict IsCanceled (will the booking be canceled?)."""

# Import helper functions and feature definitions from the project
from src.data.split import split_data  # Splits the dataset into train and test sets
from src.features.selection import CLASSIFICATION_FEATURES, CLASSIFICATION_TARGET  # Input features and target column (IsCanceled)
from src.preprocessing.pipeline import load_prepared_data  # Loads the cleaned and preprocessed dataset


def get_classification_data():
    """Return X_train, X_test, y_train, y_test for the cancellation task.

    Same cleaning and the same 80/20 split (seed 42, stratified on IsCanceled)
    as the other tasks, so every classification script sees the same rows.
    """
    # 1. Load the cleaned and prepared dataset
    df = load_prepared_data()
    
    # 2. Split data 80% train / 20% test using a fixed seed (42) for reproducibility
    # stratify_col ensures the cancellation rate is balanced across both train and test sets
    train, test = split_data(df, stratify_col=CLASSIFICATION_TARGET)
    
    # 3. Separate input features (X) from the target variable (y) for training
    X_train, y_train = train[CLASSIFICATION_FEATURES], train[CLASSIFICATION_TARGET]
    
    # 4. Separate input features (X) from the target variable (y) for testing
    X_test, y_test = test[CLASSIFICATION_FEATURES], test[CLASSIFICATION_TARGET]
    
    # 5. Return all four splits ready for any classification model
    return X_train, X_test, y_train, y_test


# Runs only when executing this script directly (used for quick verification)
if __name__ == "__main__":
    # Load the splits
    X_train, X_test, y_train, y_test = get_classification_data()
    
    # Print dataset dimensions to verify the 80/20 split
    print("X_train:", X_train.shape, "| X_test:", X_test.shape)
    
    # Print cancellation percentages to confirm stratification worked properly
    print(f"Canceled: train {y_train.mean():.1%}, test {y_test.mean():.1%}")