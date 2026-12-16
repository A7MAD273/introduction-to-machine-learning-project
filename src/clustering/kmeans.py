"""K-Means.

1. Choose k.
2. Put k centers (k-means++ spreads them apart, random puts them anywhere).
3. Each point joins the nearest center.
4. Each center moves to the mean of its points.
5. Repeat 3-4 until the centers stop moving.
6. Do it 10 times with different starts (n_init=10) and keep the best.
"""

import pandas as pd
from sklearn.cluster import KMeans

from src.clustering.metrics import is_good_split, pick_best, score
from src.data.split import SEED

# untuned: scikit-learn default
BASELINE = {"n_clusters": 8, "init": "k-means++"}

# tuning: values to try
SEARCH_SPACE = {
    "n_clusters": [2, 3, 4, 5, 6, 7, 8, 9, 10],
    "init": ["k-means++", "random"],
}


def fit(X, params):
    model = KMeans(n_clusters=params["n_clusters"], init=params["init"], n_init=10, random_state=SEED)
    labels = model.fit_predict(X)  # finds the centers, then returns the cluster number of each booking
    return model, labels


def run_kmeans(X):
    # 1) untuned
    model, labels = fit(X, BASELINE)
    baseline = {"params": BASELINE, **score(X, labels)}

    # 2) tuning: try every k and init
    rows = []
    for k in SEARCH_SPACE["n_clusters"]:
        for init in SEARCH_SPACE["init"]:
            params = {"n_clusters": k, "init": init}
            model, labels = fit(X, params)
            rows.append({**params, **score(X, labels),
                         # inertia = sum of squared distances to the nearest center (for the elbow plot)
                         "inertia": round(model.inertia_, 1), "valid": is_good_split(labels)})
    tuning = pd.DataFrame(rows)

    # 3) tuned = best setting, fitted again
    best = pick_best(tuning)
    best_params = {"n_clusters": int(best["n_clusters"]), "init": best["init"]}
    model, labels = fit(X, best_params)
    tuned = {"params": best_params, **score(X, labels)}

    return {"baseline": baseline, "tuned": tuned, "tuning": tuning, "model": model, "labels": labels}
