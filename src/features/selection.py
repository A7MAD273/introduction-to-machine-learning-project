"""Feature lists for each task, from the leakage audit.

Prediction point (regression and classification): the moment the booking is confirmed.
Analysis point (clustering): booking time.
Reasons for every column are in the report (full decision table).

Not done here (it learns from data, so it belongs in each task's pipeline,
fitted on the training set only):
- Agent: fill missing with "None", group rare agents into "Other"
  (OneHotEncoder(min_frequency=..., handle_unknown="infrequent_if_exist")).
- Children: fill the 4 missing values with 0.
"""

from src.data.load_data import load_raw_data
from src.preprocessing.clean import clean_data

REGRESSION_TARGET = "ADR"
CLASSIFICATION_TARGET = "IsCanceled"

# Removed from regression and classification
LEAKAGE_COLUMNS = [
    "ReservationStatus",         # equals the label
    "ReservationStatusDate",     # set when the booking ends
    "AssignedRoomType",          # decided at arrival
    "BookingChanges",            # grows after booking
    "RequiredCarParkingSpaces",  # requested at arrival
    "TotalOfSpecialRequests",    # grows after booking
    "Country",                   # may be set or corrected at arrival
]
NOT_USEFUL_COLUMNS = [
    "ArrivalDateYear",           # does not repeat, can't generalize to future years
    "DistributionChannel",       # copy of MarketSegment
]

REGRESSION_FEATURES = [
    "LeadTime",
    "ArrivalDateMonth",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "Meal",
    "MarketSegment",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "ReservedRoomType",
    "DepositType",
    "Agent",
    "HasCompany",
    "DaysInWaitingList",
    "CustomerType",
]

# Same as regression + the price (known at booking)
# Why these 15 (out of 31)? Describe the booking AT BOOKING TIME:
#   WHEN?      LeadTime, arrival date
#   HOW LONG?  weekend nights, week nights
#   WHO?       Adults, Children, HasCompany, CustomerType
#   HOW?       MarketSegment, Agent
#   WHAT?      Meal, ReservedRoomType, ADR (price)
# Left out of the 31:
#   - known AFTER booking (status, assigned room, changes, requests, parking)
#   - IsCanceled -> kept OUT on purpose, used AFTER clustering to describe groups
#   - duplicates (DistributionChannel = MarketSegment, week number = month)
#   - mostly empty (Company -> kept only as HasCompany yes/no)
#   - mostly zero (Babies, previous cancellations)
# Then the feature test cut 15 -> 12 -> 10 (see below).
CLASSIFICATION_FEATURES = REGRESSION_FEATURES + ["ADR"]

CLUSTERING_FEATURES = [
    "LeadTime",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Meal",
    "MarketSegment",
    "ReservedRoomType",
    "Agent",
    "CustomerType",
    "ADR",
]
# Removed: they split the bookings by year, not by booking type
CLUSTERING_DATE_COLUMNS = [
    "ArrivalDateYear",
    "ArrivalDateMonth",
    "ArrivalDateDayOfMonth",
]

# Removed: almost always 0, so the jump to 1 alone decided the clusters
CLUSTERING_ZERO_ONE_COLUMNS = [
    "Children",
    "HasCompany",
]

# Used after clustering only, to describe the groups (not to build them)
CLUSTERING_DESCRIBE_ONLY = CLUSTERING_DATE_COLUMNS + CLUSTERING_ZERO_ONE_COLUMNS



def add_features(df):
    """Add engineered columns. Return a copy."""
    df = df.copy()
    df["HasCompany"] = df["Company"].notna().astype(int)  # Company is 95% empty
    return df


if __name__ == "__main__":
    df = add_features(clean_data(load_raw_data()))
    lists = {
        "Regression": REGRESSION_FEATURES,
        "Classification": CLASSIFICATION_FEATURES,
        "Clustering": CLUSTERING_FEATURES,
    }
    for name, cols in lists.items():
        missing = [c for c in cols if c not in df.columns]
        print(f"{name}: {len(cols)} features, missing columns: {missing}")

    assert REGRESSION_TARGET not in REGRESSION_FEATURES
    assert CLASSIFICATION_TARGET not in CLASSIFICATION_FEATURES
    assert CLASSIFICATION_TARGET not in CLUSTERING_FEATURES
    for cols in lists.values():
        assert not set(cols) & set(LEAKAGE_COLUMNS)
    print("All checks passed.")