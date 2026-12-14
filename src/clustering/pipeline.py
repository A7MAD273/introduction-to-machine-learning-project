"""Run the whole clustering task and save the results, or show saved results."""

from pathlib import Path

import joblib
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

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
ARTIFACTS = ROOT / "artifacts" / "clustering"


def run_clustering():
    # 1) data
    print("Preparing data...")
    df, X_scaled, X_pca, preprocessor, pca = prepare_data()
    sample = random_sample(len(df))  # 5,000 random bookings for the dendrogram and 2D plot

    # 2) the 3 algorithms: untuned + tuning + tuned
    print("K-Means...")
    kmeans = run_kmeans(X_pca)
    print("Agglomerative (all rows, needs about 25 GB RAM -> run on Colab)...")
    agglomerative = run_agglomerative(X_pca)
    print("DBSCAN (all rows, takes a while)...")
    dbscan = run_dbscan(X_pca)
    results = {"kmeans": kmeans, "agglomerative": agglomerative, "dbscan": dbscan}

    # 3) untuned vs tuned table
    rows = []
    for name, result in results.items():
        for stage in ("baseline", "tuned"):
            rows.append({"algorithm": name, "stage": stage, **result[stage]})
    comparison = pd.DataFrame(rows)

    # 4) final model: best in at least 2 of the 3 measures (see metrics.py)
    best_name = pick_final_model(results)
    profiles = describe_clusters(df, results[best_name]["labels"])

    # 5) save tables
    TABLES.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(TABLES / "clustering_baseline_vs_tuned.csv", index=False)
    for name, result in results.items():
        result["tuning"].to_csv(TABLES / f"clustering_{name}_tuning.csv", index=False)
    profiles.to_csv(TABLES / "clustering_cluster_profiles.csv", index=False)
    features = feature_test(df)
    features.to_csv(TABLES / "clustering_feature_test.csv", index=False)
    pd.DataFrame({
        "component": range(1, pca.n_components_ + 1),
        "information_pct": (pca.explained_variance_ratio_ * 100).round(2),
    }).to_csv(TABLES / "clustering_pca_variance.csv", index=False)

    # 6) save figures
    plot_pca_variance(pca, FIGURES)
    plot_kmeans_k(kmeans["tuning"], FIGURES)
    plot_dendrogram(X_pca[sample], FIGURES)          # 5,000 random bookings
    plot_birch_dendrogram(X_pca, FIGURES)            # all bookings (BIRCH)
    plot_k_distance(X_pca, dbscan["tuned"]["params"]["eps"], dbscan["tuned"]["params"]["min_samples"], FIGURES)
    plot_pca_2d(X_scaled, sample, {
        f"K-Means {kmeans['tuned']['params']}": kmeans["labels"][sample],
        f"Agglomerative {agglomerative['tuned']['params']}": agglomerative["labels"][sample],
        f"DBSCAN {dbscan['tuned']['params']}": dbscan["labels"][sample],
    }, FIGURES)
    plot_lda_2d(X_pca, results[best_name]["labels"], best_name, FIGURES)  # all bookings (LDA)

    # 7) save the fitted steps and models (so results can be shown without training again)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, ARTIFACTS / "preprocessor.joblib")
    joblib.dump(pca, ARTIFACTS / "pca.joblib")
    for name, result in results.items():
        joblib.dump(result["model"], ARTIFACTS / f"{name}_tuned.joblib")
    joblib.dump({"best": best_name, "params": results[best_name]["tuned"]["params"]},
                ARTIFACTS / "best_model.joblib")

    # 8) print
    print("\n=== Feature test (15 -> 12 -> 10) ===")
    print(features.to_string(index=False))
    print("\n=== Untuned vs tuned ===")
    print(comparison.to_string(index=False))
    print(f"\nSelected model: {best_name} {results[best_name]['tuned']['params']}")
    print("\n=== Clusters ===")
    print(profiles.to_string(index=False))


def show_saved_results():
    """Show the saved results without training again."""
    best_file = ARTIFACTS / "best_model.joblib"
    if not best_file.exists():
        print("No saved results yet. Run: python main.py cluster")
        return
    best = joblib.load(best_file)
    model = joblib.load(ARTIFACTS / f"{best['best']}_tuned.joblib")
    print(f"Selected model: {best['best']} {best['params']} (loaded: {type(model).__name__})")
    print("\n=== Untuned vs tuned ===")
    print(pd.read_csv(TABLES / "clustering_baseline_vs_tuned.csv").to_string(index=False))
    print("\n=== Clusters ===")
    print(pd.read_csv(TABLES / "clustering_cluster_profiles.csv").to_string(index=False))