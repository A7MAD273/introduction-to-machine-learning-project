"""The 3 internal evaluation measures.

Silhouette         higher is better (-1 to 1)  -> looks at each point
Davies-Bouldin     lower is better  (0 to inf) -> looks at each pair of clusters
Calinski-Harabasz  higher is better (0 to inf) -> looks at all clusters at once
"""

import numpy as np
import pandas as pd
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from src.clustering.preprocessing import random_sample


def score(X, labels):
    """Return the number of clusters, % noise, and the 3 measures. Noise (-1) is left out."""
    noise = labels == -1
    X, labels = X[~noise], labels[~noise]
    result = {
        "n_clusters": len(set(labels)),
        "noise_pct": round(noise.mean() * 100, 2),
        "silhouette": np.nan,
        "davies_bouldin": np.nan,
        "calinski_harabasz": np.nan,
    }
    if result["n_clusters"] < 2:  # the measures need at least 2 clusters
        return result

    # Silhouette needs the distance between every two points -> use 5,000 random points
    sample = random_sample(len(X))
    if len(set(labels[sample])) >= 2:
        result["silhouette"] = round(silhouette_score(X[sample], labels[sample]), 4)
    result["davies_bouldin"] = round(davies_bouldin_score(X, labels), 4)
    result["calinski_harabasz"] = round(calinski_harabasz_score(X, labels), 2)
    return result


def is_good_split(labels, min_share=0.02, max_share=0.90):
    """Rule for choosing the tuned setting:
    at least 2 clusters with >= 2% of the bookings each, and no cluster above 90%.
    (A segment must be big enough to be useful: "substantiality", Dolnicar et al. 2018.)
    """
    labels = labels[labels != -1]
    if len(labels) == 0:
        return False
    shares = np.bincount(labels) / len(labels)
    return (shares >= min_share).sum() >= 2 and shares.max() <= max_share


def pick_best(table):
    """Highest Silhouette among the settings that passed the rule."""
    good = table[table["valid"]]
    if good.empty:  # nothing passed the rule -> use all settings that have a Silhouette
        good = table.dropna(subset=["silhouette"])
    return good.sort_values("silhouette", ascending=False).iloc[0]


def pick_final_model(results):
    """Final model: the one that is best in at least 2 of the 3 measures.
    If no model wins 2: standardize each measure, take the average, highest wins."""
    tuned = pd.DataFrame({name: r["tuned"] for name, r in results.items()}).T
    scores = pd.DataFrame({
        "silhouette": tuned["silhouette"],
        "davies_bouldin": -tuned["davies_bouldin"],  # lower is better -> flip the sign
        "calinski_harabasz": tuned["calinski_harabasz"],
    }).astype(float)

    wins = scores.idxmax().value_counts()  # how many measures each model wins
    if wins.max() >= 2:
        return wins.idxmax()

    z = (scores - scores.mean()) / scores.std()  # standardize each measure
    return z.mean(axis=1).idxmax()