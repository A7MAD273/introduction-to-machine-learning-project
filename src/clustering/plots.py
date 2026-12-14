"""Clustering figures, saved to outputs/figures/."""

import matplotlib
matplotlib.use("Agg")  # save figures without opening a window
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import Birch
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import NearestNeighbors

from src.data.split import SEED


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pca_variance(pca, folder):
    """How much information (eigenvalue) each PCA component holds."""
    share = pca.explained_variance_ratio_ * 100
    components = np.arange(1, len(share) + 1)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(components, share, label="each component")
    ax.plot(components, np.cumsum(share), "o-", color="black", label="total")
    ax.set_xlabel("PCA component")
    ax.set_ylabel("% of information")
    ax.set_title("PCA: information kept by each component")
    ax.legend()
    save(fig, folder, "clustering_pca_variance.png")


def plot_kmeans_k(tuning, folder):
    """K-Means: Silhouette and inertia (elbow) for each k."""
    t = tuning[tuning["init"] == "k-means++"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(t["n_clusters"], t["silhouette"], "o-")
    axes[0].set_title("Silhouette for each k (higher is better)")
    axes[1].plot(t["n_clusters"], t["inertia"], "o-")
    axes[1].set_title("Elbow: inertia for each k")
    for ax in axes:
        ax.set_xlabel("k (number of clusters)")
    save(fig, folder, "clustering_kmeans_k.png")


def plot_dendrogram(X_sample, folder):
    """Agglomerative: the merge steps as a tree (ward, last 30 merges)."""
    fig, ax = plt.subplots(figsize=(11, 4))
    dendrogram(linkage(X_sample, method="ward"), truncate_mode="lastp", p=30, ax=ax)
    ax.set_title("Dendrogram (ward, 5,000 random bookings)")
    ax.set_ylabel("merge distance")
    save(fig, folder, "clustering_dendrogram.png")


def plot_birch_dendrogram(X, folder, threshold=1.5):
    """Dendrogram for big data with BIRCH (works on all bookings, little memory):
    1. BIRCH summarizes all bookings into small subclusters
       (bookings closer than `threshold` go together).
    2. Ward merges the subcluster centers into a tree."""
    centers = Birch(threshold=threshold, n_clusters=None).fit(X).subcluster_centers_
    fig, ax = plt.subplots(figsize=(11, 4))
    dendrogram(linkage(centers, method="ward"), truncate_mode="lastp", p=30, ax=ax)
    ax.set_title(f"BIRCH dendrogram (all {len(X):,} bookings -> {len(centers)} subclusters, last 30 merges)")
    ax.set_ylabel("merge distance")
    save(fig, folder, "clustering_dendrogram_birch.png")


def plot_k_distance(X, eps, min_samples, folder):
    """DBSCAN: distance of every booking to its min_samples-th neighbor, sorted.
    The bend of the line is a good eps."""
    distances, _ = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(np.sort(distances[:, -1]))
    ax.axhline(eps, color="red", linestyle="--", label=f"chosen eps = {eps}")
    ax.set_xlabel("bookings (sorted)")
    ax.set_ylabel(f"distance to neighbor number {min_samples}")
    ax.set_title("k-distance plot")
    ax.legend()
    save(fig, folder, "clustering_dbscan_k_distance.png")


def plot_pca_2d(X_scaled, sample, results, folder):
    """The 3 tuned results on 2 PCA axes (5,000 random bookings), one color per cluster."""
    pca_2d = PCA(n_components=2, random_state=SEED)
    points = pca_2d.fit_transform(X_scaled)[sample]
    kept = pca_2d.explained_variance_ratio_.sum() * 100

    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5))
    for ax, (name, labels) in zip(axes, results.items()):
        ax.scatter(points[:, 0], points[:, 1], c=labels, cmap="tab10", s=5)
        ax.set_title(name)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    fig.suptitle(f"Tuned clusters on 2 PCA axes ({kept:.0f}% of the information)")
    save(fig, folder, "clustering_pca_2d.png")


def plot_lda_2d(X, labels, name, folder):
    """LDA projection: the directions that separate the clusters of the final model best.
    Uses all bookings (noise points are left out)."""
    keep = labels != -1
    X, labels = X[keep], labels[keep]
    clusters = sorted(set(labels))
    n_axes = min(2, len(clusters) - 1)  # LDA gives at most (number of clusters - 1) directions
    points = LinearDiscriminantAnalysis(n_components=n_axes).fit_transform(X, labels)

    fig, ax = plt.subplots(figsize=(8, 6))
    for cluster in clusters:
        mine = points[labels == cluster]
        if n_axes == 2:
            ax.scatter(mine[:, 0], mine[:, 1], s=2, alpha=0.3, label=f"cluster {cluster}")
        else:  # only 2 clusters -> only 1 direction
            ax.hist(mine[:, 0], bins=60, alpha=0.6, label=f"cluster {cluster}")
    ax.set_xlabel("LD1")
    ax.set_ylabel("LD2" if n_axes == 2 else "bookings")
    ax.legend(markerscale=5)
    ax.set_title(f"LDA projection of all {len(X):,} bookings ({name})")
    save(fig, folder, "clustering_lda_2d.png")