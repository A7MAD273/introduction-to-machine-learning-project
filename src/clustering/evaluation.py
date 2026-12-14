"""Feature test (15 -> 12 -> 10) and the description of each cluster."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from src.clustering.metrics import score
from src.data.split import SEED
from src.features.selection import CLUSTERING_DATE_COLUMNS, CLUSTERING_FEATURES, CLUSTERING_ZERO_ONE_COLUMNS
from src.preprocessing.pipeline import build_preprocessor


def feature_test(df):
    """K-Means (k = 3, 4, 5) on each feature set, to show why we chose 10 features."""
    def scale(columns):
        return build_preprocessor(df[columns]).fit_transform(df[columns])

    features_12 = CLUSTERING_FEATURES + CLUSTERING_ZERO_ONE_COLUMNS
    features_15 = features_12 + CLUSTERING_DATE_COLUMNS
    X_10 = scale(CLUSTERING_FEATURES)

    tests = {
        "15 features (Milestone 1)": scale(features_15),
        "12 features (no dates)": scale(features_12),
        "10 features (no dates, no Children/HasCompany)": X_10,
        "10 features + PCA 90%": PCA(n_components=0.90, random_state=SEED).fit_transform(X_10),
    }

    rows = []
    for name, X in tests.items():
        for k in (3, 4, 5):
            labels = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(X)
            year_by_cluster = df.groupby(labels)["ArrivalDateYear"].mean()
            rows.append({
                "features": name,
                "columns": X.shape[1],
                "k": k,
                **score(X, labels),
                "biggest_cluster_pct": round(np.bincount(labels).max() / len(labels) * 100, 1),
                # if this is high, the clusters are split by year
                "year_difference": round(year_by_cluster.max() - year_by_cluster.min(), 2),
            })
    return pd.DataFrame(rows)


def describe_clusters(df, labels):
    """Average booking in each cluster.
    Columns marked post_hoc were NOT used to build the clusters, only to describe them."""
    data = df.assign(cluster=labels, nights=df["StaysInWeekendNights"] + df["StaysInWeekNights"])
    table = data.groupby("cluster").agg(
        bookings=("ADR", "size"),
        lead_time=("LeadTime", "mean"),
        price_adr=("ADR", "mean"),
        adults=("Adults", "mean"),
        nights=("nights", "mean"),
        post_hoc_children=("Children", "mean"),
        post_hoc_company_pct=("HasCompany", lambda s: s.mean() * 100),
        post_hoc_cancel_pct=("IsCanceled", lambda s: s.mean() * 100),
        post_hoc_special_requests=("TotalOfSpecialRequests", "mean"),
        post_hoc_peak_month=("ArrivalDateMonth", lambda s: s.mode()[0]),
    )
    table.insert(1, "share_pct", table["bookings"] / len(df) * 100)
    return table.round(2).reset_index()