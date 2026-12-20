"""Run the whole clustering task and save the results, or show saved results."""

from pathlib import Path

import joblib  # Used to save and reload fitted preprocessors, PCA, and clustering models
import pandas as pd

from src.clustering.agglomerative import run_agglomerative
from src.clustering.dbscan import run_dbscan
from src.clustering.evaluation import describe_clusters, feature_test
from src.clustering.kmeans import run_kmeans
from src.clustering.metrics import pick_final_model
from src.clustering.plots import (
    plot_birch_dendrogram,
    plot_dendrogram,
    plot_k_distance,
    plot_kmeans_k,
    plot_lda_2d,
    plot_pca_2d,
    plot_pca_variance,
)
from src.clustering.preprocessing import prepare_data, random_sample

# Standardized output directories for CSV tables, diagnostic plots, and saved model artifacts
ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
ARTIFACTS = ROOT / "artifacts" / "clustering"


def run_clustering():
    # 1) Data preparation
    # prepare_data returns the original df (for readable cluster profiles), scaled features,
    # PCA-reduced features (to reduce noise/dimensionality for distance-based clustering),
    # and the fitted preprocessor and PCA objects for later reuse
    print("Preparing data...")
    df, X_scaled, X_pca, preprocessor, pca = prepare_data()

    # Draw a fixed random sample of 5,000 bookings so dense plots (dendrogram & 2D scatter)
    # remain readable and computationally lightweight
    sample = random_sample(len(df))

    # 2) Run all 3 clustering families (centroid, hierarchical, density) on PCA features
    # Each runner executes baseline (untuned), hyperparameter tuning, and final tuned fit
    print("K-Means...")
    kmeans = run_kmeans(X_pca)
    # Agglomerative builds an O(N^2) pairwise distance matrix across all rows, hence high RAM needs
    print("Agglomerative (all rows, needs about 25 GB RAM -> run on Colab)...")
    agglomerative = run_agglomerative(X_pca)
    # DBSCAN computes neighborhood distances for every point, which takes longer on the full dataset
    print("DBSCAN (all rows, takes a while)...")
    dbscan = run_dbscan(X_pca)
    results = {"kmeans": kmeans, "agglomerative": agglomerative, "dbscan": dbscan}

    # 3) Build a unified baseline vs. tuned comparison table to quantify tuning improvements
    rows = []
    for name, result in results.items():
        for stage in ("baseline", "tuned"):
            rows.append({"algorithm": name, "stage": stage, **result[stage]})
    comparison = pd.DataFrame(rows)

    # 4) Select the winning algorithm using majority vote across internal metrics (>= 2 of 3 in metrics.py)
    # so the final choice isn't biased by a single evaluation metric
    best_name = pick_final_model(results)
    # Map the winning cluster labels back onto the original unscaled df so profiles are interpretable
    # in real-world units (e.g., actual prices, lead times, stay lengths) rather than PCA components
    profiles = describe_clusters(df, results[best_name]["labels"])

    # 5) Export all results to CSV tables for reporting and reproducibility
    TABLES.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(TABLES / "clustering_baseline_vs_tuned.csv", index=False)
    # Save each algorithm's full tuning grid to document every parameter combination tested
    for name, result in results.items():
        result["tuning"].to_csv(TABLES / f"clustering_{name}_tuning.csv", index=False)
    profiles.to_csv(TABLES / "clustering_cluster_profiles.csv", index=False)
    # Run ablation across feature subset sizes (15 -> 12 -> 10) to justify the chosen feature set
    features = feature_test(df)
    features.to_csv(TABLES / "clustering_feature_test.csv", index=False)
    # Record explained variance per PCA component to show how much information is retained
    pd.DataFrame({
        "component": range(1, pca.n_components_ + 1),
        "information_pct": (pca.explained_variance_ratio_ * 100).round(2),
    }).to_csv(TABLES / "clustering_pca_variance.csv", index=False)

    # 6) Generate diagnostic and comparison plots
    plot_pca_variance(pca, FIGURES)               # Scree/cumulative variance plot justifying PCA component count
    plot_kmeans_k(kmeans["tuning"], FIGURES)      # Score-vs-k curve justifying K-Means cluster count
    plot_dendrogram(X_pca[sample], FIGURES)       # Exact dendrogram on 5,000 sampled bookings
    plot_birch_dendrogram(X_pca, FIGURES)         # BIRCH-compressed dendrogram covering 100% of bookings without RAM overflow
    plot_k_distance(                              # k-distance elbow plot justifying DBSCAN's eps & min_samples
        X_pca,
        dbscan["tuned"]["params"]["eps"],
        dbscan["tuned"]["params"]["min_samples"],
        FIGURES,
    )
    # Side-by-side 2D PCA visualization comparing all 3 tuned models on the exact same 5,000-row sample
    plot_pca_2d(X_scaled, sample, {
        f"K-Means {kmeans['tuned']['params']}": kmeans["labels"][sample],
        f"Agglomerative {agglomerative['tuned']['params']}": agglomerative["labels"][sample],
        f"DBSCAN {dbscan['tuned']['params']}": dbscan["labels"][sample],
    }, FIGURES)
    # 2D LDA projection on all bookings using the winning labels to visualize maximum cluster separation
    plot_lda_2d(X_pca, results[best_name]["labels"], best_name, FIGURES)

    # 7) Persist fitted transformers, tuned models, and winner metadata to disk
    # This avoids re-running heavy training (like full-dataset Agglomerative) during demos or inference
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, ARTIFACTS / "preprocessor.joblib")
    joblib.dump(pca, ARTIFACTS / "pca.joblib")
    for name, result in results.items():
        joblib.dump(result["model"], ARTIFACTS / f"{name}_tuned.joblib")
    joblib.dump({"best": best_name, "params": results[best_name]["tuned"]["params"]},
                ARTIFACTS / "best_model.joblib")

    # 8) Print concise summary tables to the console
    print("\n=== Feature test (15 -> 12 -> 10) ===")
    print(features.to_string(index=False))
    print("\n=== Untuned vs tuned ===")
    print(comparison.to_string(index=False))
    print(f"\nSelected model: {best_name} {results[best_name]['tuned']['params']}")
    print("\n=== Clusters ===")
    print(profiles.to_string(index=False))


def show_saved_results():
    """Show the saved results without training again."""
    # Guard check in case the clustering pipeline hasn't been executed yet
    best_file = ARTIFACTS / "best_model.joblib"
    if not best_file.exists():
        print("No saved results yet. Run: python main.py cluster")
        return

    # Reload the winning model metadata and object directly from disk for fast inspection/presentation
    best = joblib.load(best_file)
    model = joblib.load(ARTIFACTS / f"{best['best']}_tuned.joblib")
    print(f"Selected model: {best['best']} {best['params']} (loaded: {type(model).__name__})")
    print("\n=== Untuned vs tuned ===")
    print(pd.read_csv(TABLES / "clustering_baseline_vs_tuned.csv").to_string(index=False))
    print("\n=== Clusters ===")
    print(pd.read_csv(TABLES / "clustering_cluster_profiles.csv").to_string(index=False))