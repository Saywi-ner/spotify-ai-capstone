"""
Етап 6: Рекомендаційна система
Запуск: python src/recommender.py
Вихід:  models/recommender/
"""

import os, sys, warnings, joblib
warnings.filterwarnings("ignore")

# Щоб joblib знаходив класи
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.preprocessing import StandardScaler

from recommender_models import ContentBasedRecommender, ClusterBasedRecommender, HybridRecommender

PROCESSED_PATH = "data/processed.csv"
MODEL_DIR = "models/recommender"
os.makedirs(MODEL_DIR, exist_ok=True)

AUDIO_FEATURES = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence",
    "tempo", "duration_ms",
]


def load_assets():
    df = pd.read_csv(PROCESSED_PATH)

    # Аудіо-ембедінги (encoder)
    ae_path = "models/neural/audio_embeddings.npy"
    if os.path.exists(ae_path):
        audio_emb = np.load(ae_path)
    else:
        print("  audio_embeddings.npy не знайдено, використовуємо StandardScaler-фічі")
        scaler = StandardScaler()
        audio_emb = scaler.fit_transform(df[AUDIO_FEATURES])

    # Текстові ембедінги
    text_path = "models/nlp/text_embeddings.npy"
    if os.path.exists(text_path):
        text_emb = np.load(text_path)
    else:
        print("  text_embeddings.npy не знайдено, використовуємо нулі")
        text_emb = np.zeros((len(df), 50), dtype=np.float32)

    # Кластери
    cluster_path = "models/clustering/cluster_labels.csv"
    if os.path.exists(cluster_path):
        cluster_df = pd.read_csv(cluster_path)
        if "cluster" in cluster_df.columns:
            labels = cluster_df["cluster"].values
        else:
            labels = np.zeros(len(df), dtype=int)
    else:
        print("  cluster_labels.csv не знайдено, використовуємо кластер 0")
        labels = np.zeros(len(df), dtype=int)

    # scaled audio для content-based
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[AUDIO_FEATURES])

    return df, X_scaled, audio_emb, text_emb, labels[:len(df)]


# ─── Метрики якості ───────────────────────────────────────────────────
def diversity(recs: list) -> float:
    """Середня попарна відстань між рекомендаціями (за popularity як proxy)."""
    if len(recs) < 2:
        return 0.0
    pop_vals = np.array([r["popularity"] for r in recs], dtype=float).reshape(-1, 1)
    dists = pdist(pop_vals, metric="euclidean")
    return float(dists.mean())


def novelty(recs: list) -> float:
    """Середня рідкісність треків (100 - popularity)."""
    if not recs:
        return 0.0
    return float(np.mean([100 - r["popularity"] for r in recs]))


def evaluate_system(name: str, recommender, df: pd.DataFrame, n_eval: int = 100) -> dict:
    sample_idx = np.random.choice(len(df), size=n_eval, replace=False)
    div_scores, nov_scores = [], []

    for idx in sample_idx:
        try:
            recs = recommender.recommend(int(idx), n=10)
            div_scores.append(diversity(recs))
            nov_scores.append(novelty(recs))
        except Exception:
            pass

    result = {
        "System": name,
        "Diversity (avg)": round(np.mean(div_scores), 2) if div_scores else 0,
        "Novelty (avg)": round(np.mean(nov_scores), 2) if nov_scores else 0,
    }
    print(f"  {name:<30}  diversity={result['Diversity (avg)']:.2f}  novelty={result['Novelty (avg)']:.2f}")
    return result


def demo_recommendations(cb, clust, hybrid, df: pd.DataFrame):
    """Демо: рекомендації для першого треку в датасеті."""
    print("\n  === Демо-рекомендації (трек #0) ===")
    t = df.iloc[0]
    print(f"  Запит: '{t['track_name']}' — {t['artists']} [{t['track_genre']}]")

    for sys_name, rec_fn in [("Content-Based", lambda: cb.recommend(0)),
                              ("Cluster-Based", lambda: clust.recommend(0)),
                              ("Hybrid", lambda: hybrid.recommend(0))]:
        print(f"\n  [{sys_name}]")
        for i, r in enumerate(rec_fn()[:5], 1):
            print(f"    {i}. {r['track_name']} — {r['artists']} [{r['track_genre']}] pop={r['popularity']}")


def main():
    print("=" * 55)
    print("  ЕТАП 6: Рекомендаційна система")
    print("=" * 55)

    np.random.seed(42)
    df, X_scaled, audio_emb, text_emb, labels = load_assets()
    print(f"  Датасет: {len(df)} треків")
    print(f"  Audio emb: {audio_emb.shape}  |  Text emb: {text_emb.shape}")

    # Система 1: Content-Based
    print("\n  Тренування Content-Based...")
    cb = ContentBasedRecommender(n_neighbors=11)
    cb.fit(df, X_scaled)

    # Система 2: Cluster-Based
    print("  Тренування Cluster-Based...")
    clust = ClusterBasedRecommender()
    clust.fit(df, labels)

    # Система 3: Hybrid
    print("  Тренування Hybrid (AE + TF-IDF)...")
    hybrid = HybridRecommender(n_neighbors=11, audio_weight=0.7)
    hybrid.fit(df, audio_emb, text_emb)

    # Оцінка
    print("\n  Оцінка якості на 100 випадкових треках:")
    results = [
        evaluate_system("Content-Based", cb, df),
        evaluate_system("Cluster-Based", clust, df),
        evaluate_system("Hybrid", hybrid, df),
    ]
    results_df = pd.DataFrame(results)
    print(f"\n{results_df.to_string(index=False)}")

    # Демо
    demo_recommendations(cb, clust, hybrid, df)

    # Збереження
    joblib.dump(cb, f"{MODEL_DIR}/content_based.pkl")
    joblib.dump(clust, f"{MODEL_DIR}/cluster_based.pkl")
    joblib.dump(hybrid, f"{MODEL_DIR}/hybrid.pkl")
    results_df.to_csv(f"{MODEL_DIR}/metrics.csv", index=False)
    print(f"\n✓ Збережено в {MODEL_DIR}/")


if __name__ == "__main__":
    main()
