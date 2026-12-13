
"""Prepare the data for clustering: 10 features -> scale + one-hot -> PCA."""

import numpy as np
from sklearn.decomposition import PCA

from src.data.split import SEED
from src.features.selection import CLUSTERING_FEATURES
from src.preprocessing.pipeline import build_preprocessor, load_prepared_data

PCA_VARIANCE = 0.90  # keep 90% of the information
SAMPLE_SIZE = 5000   # Silhouette, the dendrogram and the 2D plot use 5,000 random bookings


def prepare_data():
    """Return the bookings, the scaled columns, the PCA columns, and the fitted steps."""
    df = load_prepared_data()
    X = df[CLUSTERING_FEATURES]

    preprocessor = build_preprocessor(X)   # numbers: median + scale, categories: one-hot
    X_scaled = preprocessor.fit_transform(X)

    pca = PCA(n_components=PCA_VARIANCE, random_state=SEED)
    X_pca = pca.fit_transform(X_scaled)

    return df, X_scaled, X_pca, preprocessor, pca


def random_sample(n_rows, size=SAMPLE_SIZE):
    """Pick `size` random row numbers (always the same ones, because of the seed)."""
    rng = np.random.RandomState(SEED)
    return np.sort(rng.choice(n_rows, size=min(size, n_rows), replace=False))
