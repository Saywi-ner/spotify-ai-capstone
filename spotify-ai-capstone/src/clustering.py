"""
Етап 4: Кластеризація
Запуск: python src/clustering.py
Вихід:  models/clustering/
"""

import os, warnings, joblib
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

PROCESSED_PATH = "data/processed.csv"
MODEL_DIR = "models/clustering"
FIGURES_DIR = "data/figures"
os.makedirs(MODEL_DIR, exist_ok=True)

AUDIO_FEATURES = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence",
    "tempo", "duration_ms",
]

CLUSTER_NAMES = {
    0: "Енергійний електронік",
    1: "Акустичні балади",
    2: "Хіп-хоп/Реп",
    3: "Класика та інструментал",
    4: "Поп-радіо",
    5: "Латин / Ритм",
    6: "Рок та метал",
    7: "Ембієнт / Чілаут",
}


def find_optimal_k(X_scaled: np.ndarray, k_range=range(2, 16)) -> int:
    print("  Пошук оптимального k (elbow + silhouette)...")
    sample_idx = np.random.choice(len(X_scaled), size=min(10_000, len(X_scaled)), replace=False)
    X_sample = X_scaled[sample_idx]

    inertias, sil_scores = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_sample)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_sample, km.labels_, sample_size=5000))
        print(f"    k={k:2d}  inertia={km.inertia_:.0f}  silhouette={sil_scores[-1]:.3f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(list(k_range), inertias, "o-", color="#4C72B0")
    ax1.set_title("Метод ліктя (Elbow)\n(шукаємо точку згину)", fontweight="bold")
    ax1.set_xlabel("Кількість кластерів k")
    ax1.set_ylabel("Inertia")

    ax2.plot(list(k_range), sil_scores, "o-", color="#DD8452")
    best_k = list(k_range)[np.argmax(sil_scores)]
    ax2.axvline(x=best_k, color="red", linestyle="--", label=f"Найкраще k={best_k}")
    ax2.set_title("Silhouette Score\n(вищий = кращий)", fontweight="bold")
    ax2.set_xlabel("Кількість кластерів k")
    ax2.set_ylabel("Silhouette")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/clustering_elbow_silhouette.png", dpi=120)
    plt.close()
    print(f"  → clustering_elbow_silhouette.png  (рекомендоване k={best_k})")
    return best_k


def run_kmeans(X_scaled: np.ndarray, k: int):
    print(f"\n  K-Means  k={k}...")
    km = KMeans(n_clusters=k, random_state=42, n_init=20)
    labels = km.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels, sample_size=10_000)
    print(f"  K-Means silhouette = {sil:.3f}")
    return km, labels


def run_dbscan(X_scaled: np.ndarray):
    print("  DBSCAN eps=0.8, min_samples=10...")
    db = DBSCAN(eps=0.8, min_samples=10, n_jobs=-1)
    labels = db.fit_predict(X_scaled)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = (labels == -1).sum()
    sil = silhouette_score(X_scaled[labels != -1], labels[labels != -1],
                           sample_size=min(10_000, (labels != -1).sum())) if n_clusters > 1 else 0
    print(f"  DBSCAN: {n_clusters} кластерів, {n_noise} шумових точок, sil={sil:.3f}")
    return labels


def plot_cluster_heatmap(df: pd.DataFrame, labels: np.ndarray, k: int) -> None:
    df_c = df[AUDIO_FEATURES].copy()
    df_c["cluster"] = labels
    cluster_means = df_c.groupby("cluster")[AUDIO_FEATURES].mean()

    # Нормалізація для heatmap
    norm = (cluster_means - cluster_means.min()) / (cluster_means.max() - cluster_means.min())

    fig, ax = plt.subplots(figsize=(14, max(6, k)))
    sns.heatmap(norm, annot=True, fmt=".2f", cmap="YlOrRd",
                linewidths=0.5, ax=ax, annot_kws={"size": 8})
    ax.set_title("Середні значення фіч по кластерах (нормалізовано)\n"
                 "(яскравіший = характерніша риса кластера)", fontweight="bold")
    ax.set_xlabel("Аудіо-фіча")
    ax.set_ylabel("Кластер")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/clustering_heatmap.png", dpi=120)
    plt.close()
    print("  → clustering_heatmap.png")


def plot_pca_projection(X_scaled: np.ndarray, labels: np.ndarray) -> PCA:
    print("  PCA 2D проєкція...")
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_scaled)

    fig, ax = plt.subplots(figsize=(12, 8))
    scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1],
                         c=labels, cmap="tab10", alpha=0.3, s=5)
    ax.set_title(f"PCA-проєкція кластерів\n"
                 f"(пояснено {pca.explained_variance_ratio_.sum()*100:.1f}% дисперсії)", fontweight="bold")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    plt.colorbar(scatter, ax=ax, label="Кластер")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/clustering_pca.png", dpi=120)
    plt.close()
    print("  → clustering_pca.png")
    return pca


def try_umap(X_scaled: np.ndarray, labels: np.ndarray) -> None:
    try:
        import umap
        print("  UMAP проєкція (підвибірка 5000)...")
        idx = np.random.choice(len(X_scaled), size=min(5000, len(X_scaled)), replace=False)
        reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=30, min_dist=0.1)
        X_umap = reducer.fit_transform(X_scaled[idx])

        fig, ax = plt.subplots(figsize=(12, 8))
        sc = ax.scatter(X_umap[:, 0], X_umap[:, 1],
                        c=labels[idx], cmap="tab10", alpha=0.4, s=8)
        ax.set_title("UMAP-проєкція кластерів\n"
                     "(UMAP краще зберігає локальну структуру ніж PCA)", fontweight="bold")
        plt.colorbar(sc, ax=ax, label="Кластер")
        plt.tight_layout()
        plt.savefig(f"{FIGURES_DIR}/clustering_umap.png", dpi=120)
        plt.close()
        print("  → clustering_umap.png")
    except ImportError:
        print("  umap-learn не встановлено, пропускаємо UMAP")


def main():
    print("=" * 55)
    print("  ЕТАП 4: Кластеризація")
    print("=" * 55)

    df = pd.read_csv(PROCESSED_PATH)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[AUDIO_FEATURES])

    best_k = find_optimal_k(X_scaled)
    # Обмежуємо до 8 для читабельності
    k = min(best_k, 8)

    km, labels = run_kmeans(X_scaled, k)
    _ = run_dbscan(X_scaled)

    plot_cluster_heatmap(df, labels, k)
    pca = plot_pca_projection(X_scaled, labels)
    try_umap(X_scaled, labels)

    # Топ-3 жанри в кожному кластері
    df["cluster"] = labels
    print("\n  Характеристика кластерів:")
    for c in sorted(df["cluster"].unique()):
        top3 = df[df["cluster"] == c]["track_genre"].value_counts().head(3).index.tolist()
        name = CLUSTER_NAMES.get(c, f"Кластер {c}")
        print(f"    #{c} '{name}': {top3}")

    # Збереження
    df["cluster"] = labels
    df[["track_id", "cluster"]].to_csv(f"{MODEL_DIR}/cluster_labels.csv", index=False)
    joblib.dump(km, f"{MODEL_DIR}/kmeans.pkl")
    joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")
    joblib.dump(pca, f"{MODEL_DIR}/pca.pkl")
    np.save(f"{MODEL_DIR}/X_scaled.npy", X_scaled)
    print(f"\n✓ Збережено в {MODEL_DIR}/")


if __name__ == "__main__":
    main()
