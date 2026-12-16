from src.data.load_data import load_raw_data


def clean_data(df):
    """Remove duplicate and invalid bookings. Return a cleaned copy."""
    df = df.copy()

    # Exact copies of the same booking would count twice and could end up in
    # both train and test, which makes the test score look better than it is.
    df = df.drop_duplicates()

    # Fixed rules (not learned from the data), so it is safe to apply them before the split:
    # - a booking with 0 guests or 0 nights is not a real stay (data entry error)
    # - ADR above 1000 is an extreme outlier (one booking at 5400) that would pull
    #   the regression model and the scaler
    guests = df["Adults"] + df["Children"].fillna(0) + df["Babies"]
    nights = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    valid = (guests > 0) & (nights > 0) & (df["ADR"] <= 1000)
    df = df[valid]

    return df.reset_index(drop=True)


if __name__ == "__main__":
    raw = load_raw_data()
    clean = clean_data(raw)
    print("Before:", raw.shape)
    print("After: ", clean.shape)
    print("Removed:", len(raw) - len(clean))