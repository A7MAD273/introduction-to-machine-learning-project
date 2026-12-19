"""
This file opens our hotel bookings data (H2.csv), cleans up the text in it,
and gives it back as a table that the rest of the project can use.
"""
import numpy as np    # tool for math; we use it here for its "empty cell" value (np.nan)
import pandas as pd   # tool for working with tables, like Excel in Python

from pathlib import Path   # helps us build folder paths that work on any computer

# Where the data file is: go up to the main project folder, then into data/H2.csv
DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "H2.csv"

# The size we expect the table to be: 79,330 bookings (rows) and 31 details per booking (columns).
# We check this later to make sure we opened the right file and nothing is missing.
EXPECTED_SHAPE = (79330, 31)


def load_raw_data(path=DATA_PATH):
    """Read H2.csv, clean the text values, and return a DataFrame."""
    df = pd.read_csv(path)   # open the file and turn it into a table

    # Find every column that holds words instead of numbers (like meal type or country)
    text_columns = df.select_dtypes(exclude="number").columns
    for col in text_columns:
        # Remove extra spaces around the words.
        # The file has words with spaces after them, e.g. "BB       " -> "BB".
        # Without this, "BB" and "BB   " would look like two different meal types.
        df[col] = df[col].str.strip()

    # In this file, an empty travel agent or company is written as the word "NULL".
    # We swap that word for a real "empty" value, so Python knows the cell is empty
    # and doesn't treat "NULL" as the name of an agent.
    df = df.replace("NULL", np.nan)

    # Safety check: is the table the size we expected?
    # If not, stop right here with a clear error, instead of letting the rest of
    # the project run on the wrong or broken data.
    if df.shape != EXPECTED_SHAPE:
        raise ValueError(f"Expected {EXPECTED_SHAPE}, but got {df.shape}")

    return df   # hand back the clean table


# This part runs only when you start this file directly, to test it quickly.
# It does not run when another file borrows load_raw_data from here.
if __name__ == "__main__":
    df = load_raw_data()                        # open and clean the data
    print(df.shape)                             # print the size: (rows, columns)
    pd.set_option("display.max_columns", None)  # show all columns when printing, don't hide any
    print(df.head())                            # print the first 5 bookings to see what they look like
    print("Missing Agent:", df["Agent"].isna().sum())   # count bookings with no travel agent, to check the "NULL" fix worked