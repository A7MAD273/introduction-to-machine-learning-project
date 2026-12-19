"""
This file looks at every column in our hotel bookings data (H2.csv)
and makes pictures that help us understand it.

How to run it (from the main project folder):
    python -m src.data.eda_plots

The pictures are saved in the folder outputs/figures/.
"""
# ---------- Tools we need ----------
import os                  # helps us make folders and file names
from pathlib import Path   # another way to work with folder paths

import matplotlib
matplotlib.use("Agg")  # save pictures to files instead of opening a window (works on any computer)
import matplotlib.pyplot as plt   # the main tool for drawing pictures
import numpy as np                # tool for math
import pandas as pd               # tool for working with tables, like Excel in Python
import seaborn as sns             # makes nicer looking pictures

from src.data.load_data import load_raw_data   # our own function that opens the bookings file

sns.set_theme(style="whitegrid")   # give every picture the same clean look with a light grid

# The folder where we save the pictures: go up to the main project folder, then into outputs/figures
FIGURES_DIR = Path(__file__).resolve().parents[2] / "outputs" / "figures"


def is_discrete(s: pd.Series, max_unique: int = 15) -> bool:
    """Decide if a column holds labels (like meal type) or real numbers (like price)."""
    # It counts as "labels" if:
    #  - it holds words (like "Breakfast"), OR
    #  - it holds numbers but only a few different ones (15 or less).
    #    Example: number of adults is only 1, 2, 3 or 4, so it's better shown as bars, like labels.
    return (not pd.api.types.is_numeric_dtype(s)) or s.nunique(dropna=True) <= max_unique


def overview(s: pd.Series) -> None:
    """Print a short summary of one column."""
    print("=" * 60)
    print(f"FEATURE: {s.name}")   # the column's name
    print("=" * 60)
    print(f"dtype            : {s.dtype}")                                   # what kind of data: whole numbers, decimals, or words
    print(f"rows             : {len(s):,}")                                  # how many bookings
    print(f"missing          : {s.isna().sum():,} ({s.isna().mean():.2%})")  # how many cells are empty, and what % that is
    print(f"unique values    : {s.nunique(dropna=True):,}")                  # how many different values there are
    print(f"duplicated values: {s.duplicated().sum():,}")                    # how many values already appeared before


def analyze_categorical(s: pd.Series, out: str) -> None:
    """For a column of labels: count each label and draw a bar chart and a pie chart."""
    # If a cell is empty, write "Missing" in it, so empty cells get their own bar instead of being hidden
    s = s.astype(object).fillna("Missing")

    counts = s.value_counts(dropna=False)                                  # how many bookings have each label
    pct = s.value_counts(normalize=True, dropna=False).mul(100).round(2)   # the same, but as a % of all bookings
    table = pd.DataFrame({"count": counts, "percent": pct})               # put both in one small table
    print("\nValue counts:")
    print(table.head(20).to_string())                                      # print the 20 most common labels

    # If the column has only 2 answers (like yes/no, e.g. "was the booking cancelled?")
    if len(counts) == 2:
        ratio = counts.max() / counts.min()   # how many times bigger the common answer is than the rare one
        print(f"\nBinary feature. Majority/minority ratio: {ratio:.2f}")
        if ratio > 3:
            # One answer is more than 3 times as common as the other.
            # This is a problem if this is the thing we're trying to predict,
            # because the computer may just learn to always guess the common answer.
            print("  -> Noticeably imbalanced; consider this if it is a target variable.")

    # Make one picture with 2 charts side by side
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    top = counts.head(20)   # only draw the 20 most common labels so the chart isn't too crowded

    # Left chart: a bar for each label. Taller bar = more bookings.
    sns.barplot(x=top.index.astype(str), y=top.values, ax=axes[0], color="#4C72B0")
    axes[0].set_title(f"Counts: {s.name}")
    axes[0].set_xlabel(s.name)
    axes[0].set_ylabel("count")
    axes[0].tick_params(axis="x", rotation=45)   # tilt the label names so they don't overlap
    for i, v in enumerate(top.values):           # write the exact number on top of each bar
        axes[0].text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=8)

    # Right chart: a pie. Each slice shows what % of all bookings have that label.
    axes[1].pie(top.values, labels=top.index.astype(str), autopct="%1.1f%%", startangle=90)
    axes[1].set_title(f"Proportions: {s.name}")

    plt.tight_layout()                                        # fix spacing so nothing overlaps
    path = os.path.join(out, f"{s.name}_categorical.png")     # file name for the picture
    fig.savefig(path, dpi=150)                                # save the picture
    plt.close(fig)                                            # close it to free up memory, since we make many pictures
    print(f"\nSaved plot -> {path}")


def analyze_numeric(s: pd.Series, out: str) -> None:
    """For a column of real numbers (like price): print simple stats and draw 4 charts."""
    x = s.dropna()   # leave out empty cells so the math works

    # Basic numbers: count, average, smallest, biggest, how spread out the values are,
    # and checkpoints, e.g. "25%" = a quarter of bookings are below this value
    desc = x.describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    print("\nDescriptive statistics:")
    print(desc.round(3).to_string())

    # skewness: 0 = values spread evenly on both sides.
    #           Positive = most values are small, with a few very big ones.
    print(f"\nskewness : {x.skew():.3f}")
    # kurtosis: a big number means there are many extreme values far from the average
    print(f"kurtosis : {x.kurt():.3f}")
    print(f"zeros    : {(x == 0).sum():,} ({(x == 0).mean():.2%})")   # how many values are exactly 0
    print(f"negatives: {(x < 0).sum():,}")   # how many are below 0 (a negative price would be a mistake in the data)

    # Find unusual values (outliers) with the common "box" rule:
    q1, q3 = x.quantile([0.25, 0.75])   # the value a quarter of the way up, and three quarters of the way up
    iqr = q3 - q1                       # the range that holds the middle half of the bookings
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr   # anything far below or far above that range counts as unusual
    outliers = x[(x < lo) | (x > hi)]
    print(f"\nIQR outlier bounds: [{lo:.2f}, {hi:.2f}]")
    print(f"outliers: {len(outliers):,} ({len(outliers) / len(x):.2%})")   # how many unusual values, and what %

    # Make one picture with 4 charts (2 rows, 2 columns)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # Chart 1 (top left): bars showing which values are common and which are rare,
    # plus a smooth curve over the bars that shows the same shape
    sns.histplot(x, kde=True, bins=40, ax=axes[0, 0], color="#4C72B0")
    # Red line = the average. Green line = the middle value.
    # If they're far apart, a few very big (or very small) values are pulling the average.
    axes[0, 0].axvline(x.mean(), color="red", ls="--", label=f"mean={x.mean():.1f}")
    axes[0, 0].axvline(x.median(), color="green", ls="--", label=f"median={x.median():.1f}")
    axes[0, 0].legend()
    axes[0, 0].set_title("Histogram + KDE")

    # Chart 2 (top right): the box holds the middle half of the bookings,
    # the line inside is the middle value, and dots outside are the unusual values
    sns.boxplot(x=x, ax=axes[0, 1], color="#55A868")
    axes[0, 1].set_title("Boxplot")

    # Chart 3 (bottom left): like the box chart, but wider where many bookings have that value
    sns.violinplot(x=x, ax=axes[1, 0], color="#C44E52")
    axes[1, 0].set_title("Violin plot")

    # Chart 4 (bottom right): checks if the values follow the classic "bell curve" shape.
    # If the dots sit on the straight line, they do.
    from scipy import stats
    stats.probplot(x, dist="norm", plot=axes[1, 1])
    axes[1, 1].set_title("Q-Q plot (normality)")

    plt.tight_layout()
    path = os.path.join(out, f"{s.name}_numeric.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\nSaved plot -> {path}")


def relationship_to_other_features(df: pd.DataFrame, col: str, out: str, top_n: int = 10) -> None:
    """Check which other number columns go up and down together with this column."""
    num = df.select_dtypes(include=np.number)   # keep only the columns that hold numbers
    if col not in num.columns or num.shape[1] < 2:
        return   # skip if this column is words, or if there's nothing to compare with

    # For every other number column, get a score from -1 to +1:
    #   +1 = when this column goes up, the other goes up too
    #   -1 = when this column goes up, the other goes down
    #    0 = no link at all
    # Example: do bookings made far ahead get cancelled more?
    # Then remove the column itself (it always matches itself perfectly),
    # sort from strongest link to weakest, and keep the top 10.
    corr = num.corr()[col].drop(col).sort_values(key=np.abs, ascending=False).head(top_n)
    print(f"\nTop {len(corr)} correlations with {col} (Pearson):")
    print(corr.round(3).to_string())

    # Draw a sideways bar for each of those columns. Longer bar = stronger link.
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=corr.values, y=corr.index, ax=ax, color="#4C72B0")
    ax.set_title(f"Correlation with {col}")
    plt.tight_layout()
    path = os.path.join(out, f"{col}_correlations.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved plot -> {path}")


def make_all_plots(df: pd.DataFrame, out: str = str(FIGURES_DIR)) -> None:
    """Go through every column, one by one, and make its pictures."""
    os.makedirs(out, exist_ok=True)   # create the pictures folder if it isn't there yet
    print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")   # how many bookings and columns

    for col in df.columns:   # repeat for each column
        s = df[col]
        overview(s)                        # step 1: print the short summary

        if is_discrete(s):
            analyze_categorical(s, out)    # step 2: labels -> bar chart + pie chart
        else:
            analyze_numeric(s, out)        # step 2: numbers -> stats + 4 charts

        relationship_to_other_features(df, col, out)   # step 3: which columns are linked to this one


def main() -> None:
    make_all_plots(load_raw_data())   # open the bookings file, then make all the pictures


# This part runs only when you start this file directly,
# not when another file borrows functions from it
if __name__ == "__main__":
    main()