"""DBSCAN.

eps         = radius of the circle around each point
min_samples = minimum points inside the circle (the point itself counts)

1. Every point draws a circle of radius eps and counts the points inside.
2. Count >= min_samples -> core point.
3. Core points inside each other's circle -> same cluster.
4. Not core, but inside a core's circle -> joins that cluster.
5. Not core and not inside any core's circle -> noise (label -1).
The number of clusters is not given: it comes out by itself.
"""

import pandas as pd
from sklearn.cluster import DBSCAN

from src.clustering.metrics import is_good_split, pick_best, score

# untuned: scikit-learn default
BASELINE = {"eps": 0.5, "min_samples": 5}

# tuning: values to try
# min_samples: around 2 x number of dimensions (10 PCA columns -> 20)
# eps: around the bend of the k-distance plot
SEARCH_SPACE = {
    "eps": [0.8, 1.0, 1.2, 1.4, 1.5, 1.6, 1.8, 2.0, 2.2],
    "min_samples": [10, 20, 30, 50],
}

MAX_NOISE_PCT = 25  # reject settings that leave more than 25% of bookings without a cluster


def fit(X, params):
    model = DBSCAN(eps=params["eps"], min_samples=params["min_samples"], n_jobs=-1)
    labels = model.fit_predict(X)  # cluster number of each booking, -1 = noise
    return model, labels


def run_dbscan(X):
    # 1) untuned
    model, labels = fit(X, BASELINE)
    baseline = {"params": BASELINE, **score(X, labels)}

    # 2) tuning: try every eps and min_samples
    rows = []
    for eps in SEARCH_SPACE["eps"]:
        for min_samples in SEARCH_SPACE["min_samples"]:
            params = {"eps": eps, "min_samples": min_samples}
            model, labels = fit(X, params)
            scores = score(X, labels)
            valid = is_good_split(labels) and scores["noise_pct"] <= MAX_NOISE_PCT
            rows.append({**params, **scores, "valid": valid})
            print(f"  DBSCAN eps={eps}, min_samples={min_samples}: {scores['n_clusters']} clusters")
    tuning = pd.DataFrame(rows)

    # 3) tuned = best setting, fitted again
    best = pick_best(tuning)
    best_params = {"eps": float(best["eps"]), "min_samples": int(best["min_samples"])}
    model, labels = fit(X, best_params)
    tuned = {"params": best_params, **score(X, labels)}

    return {"baseline": baseline, "tuned": tuned, "tuning": tuning, "model": model, "labels": labels}