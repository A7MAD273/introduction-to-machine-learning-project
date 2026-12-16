"""Agglomerative (hierarchical) clustering.

1. Every point starts as its own cluster.
2. Measure the distance between every two clusters (the linkage).
3. Merge the two closest clusters.
4. Repeat until k clusters are left.

Linkage: ward = merge that increases the spread inside clusters the least,
complete = two farthest points, average = average of all point pairs.
It keeps the distance between every two points in memory (about 11 GB for all
53,042 bookings; the whole clustering run peaks at about 25 GB), so we run it on
Google Colab with High-RAM (51 GB).
"""

import pandas as pd
from sklearn.cluster import AgglomerativeClustering

from src.clustering.metrics import is_good_split, pick_best, score

# untuned: scikit-learn default
BASELINE = {"n_clusters": 2, "linkage": "ward"}

# tuning: values to try
SEARCH_SPACE = {
    "n_clusters": [2, 3, 4, 5, 6, 7, 8],
    "linkage": ["ward", "complete", "average"],
}


def fit(X, params):
    model = AgglomerativeClustering(n_clusters=params["n_clusters"], linkage=params["linkage"])
    labels = model.fit_predict(X)  # merges clusters until n_clusters are left, returns each booking's cluster
    return model, labels


def run_agglomerative(X):
    # 1) untuned
    model, labels = fit(X, BASELINE)
    baseline = {"params": BASELINE, **score(X, labels)}

    # 2) tuning: try every k and linkage
    rows = []
    for k in SEARCH_SPACE["n_clusters"]:
        for linkage in SEARCH_SPACE["linkage"]:
            params = {"n_clusters": k, "linkage": linkage}
            model, labels = fit(X, params)
            rows.append({**params, **score(X, labels), "valid": is_good_split(labels)})
    tuning = pd.DataFrame(rows)

    # 3) tuned = best setting, fitted again
    best = pick_best(tuning)
    best_params = {"n_clusters": int(best["n_clusters"]), "linkage": best["linkage"]}
    model, labels = fit(X, best_params)
    tuned = {"params": best_params, **score(X, labels)}

    return {"baseline": baseline, "tuned": tuned, "tuning": tuning, "model": model, "labels": labels}