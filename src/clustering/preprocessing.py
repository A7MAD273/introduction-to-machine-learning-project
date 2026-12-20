"""Clustering step 1: 10 features -> scale + one-hot (35 cols) -> PCA (10 cols)."""

import numpy as np
from sklearn.decomposition import PCA

from src.data.split import SEED
from src.features.selection import CLUSTERING_FEATURES
from src.preprocessing.pipeline import build_preprocessor, load_prepared_data

PCA_VARIANCE = 0.90  # fewest columns keeping 90% of info -> 10 cols (91.1%)
SAMPLE_SIZE = 5000   # heavy steps only: Silhouette, dendrogram, 2D plot


def prepare_data():
    # No train/test split: no label to predict -> use ALL bookings
    df = load_prepared_data()
    X = df[CLUSTERING_FEATURES]   # our 10 columns

    # numbers: fill median + same scale | words: one-hot 0/1 -> 35 cols
    preprocessor = build_preprocessor(X)
    X_scaled = preprocessor.fit_transform(X)

    # 35 -> 10 cols: less noise/duplicates, faster
    pca = PCA(n_components=PCA_VARIANCE, random_state=SEED)
    X_pca = pca.fit_transform(X_scaled)   # what all 3 methods use

    # df = to describe groups | preprocessor, pca = saved for the app
    return df, X_scaled, X_pca, preprocessor, pca


def random_sample(n_rows, size=SAMPLE_SIZE):
    # 5,000 random rows, same ones every run (seed)
    rng = np.random.RandomState(SEED)
    return np.sort(rng.choice(n_rows, size=min(size, n_rows), replace=False))