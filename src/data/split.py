"""
This file splits the bookings into two piles:
  - a big pile (80%) the computer learns from ("train")
  - a small pile (20%) we hide and only use at the very end,
    to check how well it does on bookings it has never seen ("test")
Like studying from past exam papers, then taking a real exam with new questions.
"""
from sklearn.model_selection import train_test_split   # ready-made tool that does the splitting for us

from src.data.load_data import load_raw_data    # our function that opens the bookings file
from src.preprocessing.clean import clean_data  # our function that fixes problems in the data

# The split is random. Fixing this number means we get the exact same random split every time,
# so our results don't change each run and anyone can repeat them.
SEED = 42

# 20% of the bookings go to the test pile, kept aside and used only once, for the final check
TEST_SIZE = 0.2


def split_data(df, stratify_col=None):
    """Split the cleaned data into train (80%) and test (20%)."""
    # About 30% of all bookings were cancelled.
    # "stratify" makes sure both piles also have about 30% cancelled bookings.
    # Without it, by bad luck, one pile could get too many or too few cancellations,
    # and the final check would be unfair.
    stratify = df[stratify_col] if stratify_col else None   # only do this if we're told which column to balance

    # Do the actual split: 80% train, 20% test, same random split every time, balanced cancellations
    train, test = train_test_split(
        df, test_size=TEST_SIZE, random_state=SEED, stratify=stratify
    )

    # After shuffling, the row numbers are mixed up (like 5, 902, 17...).
    # Renumber the rows from 0 in each pile so they're neat.
    return train.reset_index(drop=True), test.reset_index(drop=True)


# This part runs only when you start this file directly, to test it quickly.
if __name__ == "__main__":
    df = clean_data(load_raw_data())                          # open the file, then clean it
    train, test = split_data(df, stratify_col="IsCanceled")   # split it, keeping cancellations balanced
    print("Train:", train.shape)   # size of the learning pile (rows, columns)
    print("Test: ", test.shape)    # size of the test pile

    # Show the % of cancelled bookings in each pile. Both should be about the same (~30%),
    # which proves the balancing worked. (IsCanceled is 1 or 0, so its average = the % cancelled.)
    print("Canceled in train:", round(train["IsCanceled"].mean() * 100, 2), "%")
    print("Canceled in test: ", round(test["IsCanceled"].mean() * 100, 2), "%")