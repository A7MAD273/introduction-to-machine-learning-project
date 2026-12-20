"""Feature test (15 -> 12 -> 10) + description of each cluster.
feature_test = justify columns | describe_clusters = interpret groups (both required)."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from src.clustering.metrics import score
from src.data.split import SEED
from src.features.selection import CLUSTERING_DATE_COLUMNS, CLUSTERING_FEATURES, CLUSTERING_ZERO_ONE_COLUMNS
from src.preprocessing.pipeline import build_preprocessor


# 1) Which columns? Proves 10 is best.
# K-Means only, no tuning: fastest, and the problem is in the DATA not the method
def feature_test(df):
    def scale(columns):   # same scale + words -> 0/1
        return build_preprocessor(df[columns]).fit_transform(df[columns])

    features_12 = CLUSTERING_FEATURES + CLUSTERING_ZERO_ONE_COLUMNS   # + Children, HasCompany
    features_15 = features_12 + CLUSTERING_DATE_COLUMNS               # + year, month, day
    X_10 = scale(CLUSTERING_FEATURES)                                 # final 10

    tests = {   # 4 versions to compare
        "15 features (Milestone 1)": scale(features_15),
        "12 features (no dates)": scale(features_12),
        "10 features (no dates, no Children/HasCompany)": X_10,
        "10 features + PCA 90%": PCA(n_components=0.90, random_state=SEED).fit_transform(X_10),
    }

    rows = []
    for name, X in tests.items():
        for k in (3, 4, 5):   # 4 versions x 3 = 12 runs
            labels = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(X)
            year_by_cluster = df.groupby(labels)["ArrivalDateYear"].mean()
            rows.append({
                "features": name,
                "columns": X.shape[1],
                "k": k,
                **score(X, labels),   # 3 quality scores
                # high = one group swallowed everything (12 cols problem)
                "biggest_cluster_pct": round(np.bincount(labels).max() / len(labels) * 100, 1),
                # high = split by YEAR, not behaviour (why dates removed)
                "year_difference": round(year_by_cluster.max() - year_by_cluster.min(), 2),
            })
    return pd.DataFrame(rows)


# 2) What is each group? Average booking per group -> gives group names
def describe_clusters(df, labels):
    data = df.assign(cluster=labels, nights=df["StaysInWeekendNights"] + df["StaysInWeekNights"])
    table = data.groupby("cluster").agg(
        bookings=("ADR", "size"),
        lead_time=("LeadTime", "mean"),
        price_adr=("ADR", "mean"),
        adults=("Adults", "mean"),
        nights=("nights", "mean"),
        # post_hoc = NOT used to build groups, only to describe (no leakage)
        post_hoc_children=("Children", "mean"),
        post_hoc_company_pct=("HasCompany", lambda s: s.mean() * 100),
        post_hoc_cancel_pct=("IsCanceled", lambda s: s.mean() * 100),
        post_hoc_special_requests=("TotalOfSpecialRequests", "mean"),
        post_hoc_peak_month=("ArrivalDateMonth", lambda s: s.mode()[0]),
    )
    table.insert(1, "share_pct", table["bookings"] / len(df) * 100)   # % of all bookings
    return table.round(2).reset_index()