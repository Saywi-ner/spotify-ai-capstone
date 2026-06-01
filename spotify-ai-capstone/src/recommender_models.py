"""
src/recommender_models.py
Окремий модуль класів рекомендера (важливо для joblib-серіалізації між скриптами).
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize


class ContentBasedRecommender:
    """Система 1: Content-Based через cosine similarity на аудіо-фічах."""

    def __init__(self, n_neighbors: int = 11):
        self.n_neighbors = n_neighbors
        self.nn = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine", algorithm="brute", n_jobs=-1)
        self.df = None

    def fit(self, df, X_scaled: np.ndarray):
        self.df = df.reset_index(drop=True)
        self.X_scaled = X_scaled
        self.nn.fit(X_scaled)
        return self

    def recommend(self, track_idx: int, n: int = 10) -> list:
        query = self.X_scaled[track_idx].reshape(1, -1)
        distances, indices = self.nn.kneighbors(query, n_neighbors=n + 1)
        result_idx = [i for i in indices[0] if i != track_idx][:n]
        return self.df.iloc[result_idx][["track_name", "artists", "track_genre", "popularity"]].to_dict("records")


class ClusterBasedRecommender:
    """Система 2: Cluster-Based з discovery mode (70% same / 30% adjacent)."""

    def __init__(self):
        self.df = None
        self.labels = None

    def fit(self, df, labels: np.ndarray):
        self.df = df.reset_index(drop=True)
        self.labels = labels
        self.df["_cluster"] = labels
        return self

    def recommend(self, track_idx: int, n: int = 10, discovery: bool = True) -> list:
        cluster = self.labels[track_idx]
        same = self.df[self.df["_cluster"] == cluster].drop(index=track_idx, errors="ignore")

        n_same = int(n * 0.7) if discovery else n
        n_adj = n - n_same

        recs = same.sample(min(n_same, len(same)), random_state=42)

        if discovery and n_adj > 0:
            all_clusters = sorted(self.df["_cluster"].unique())
            adj = [c for c in all_clusters if c != cluster]
            if adj:
                adj_cluster = adj[cluster % len(adj)]
                adj_df = self.df[self.df["_cluster"] == adj_cluster]
                adj_sample = adj_df.sample(min(n_adj, len(adj_df)), random_state=42)
                recs = recs._append(adj_sample)

        return recs.head(n)[["track_name", "artists", "track_genre", "popularity"]].to_dict("records")


class HybridRecommender:
    """Система 3: Hybrid = 70% audio embeddings + 30% text embeddings."""

    def __init__(self, n_neighbors: int = 11, audio_weight: float = 0.7):
        self.n_neighbors = n_neighbors
        self.audio_weight = audio_weight
        self.text_weight = 1.0 - audio_weight
        self.nn = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine", algorithm="brute", n_jobs=-1)
        self.df = None

    def fit(self, df, audio_emb: np.ndarray, text_emb: np.ndarray):
        self.df = df.reset_index(drop=True)

        # L2-нормалізація
        audio_norm = normalize(audio_emb, norm="l2")
        text_norm = normalize(text_emb[:len(audio_emb)], norm="l2")

        # Зважена конкатенація
        self.combined = np.hstack([
            audio_norm * self.audio_weight,
            text_norm * self.text_weight,
        ])
        self.nn.fit(self.combined)
        return self

    def recommend(self, track_idx: int, n: int = 10) -> list:
        query = self.combined[track_idx].reshape(1, -1)
        distances, indices = self.nn.kneighbors(query, n_neighbors=n + 1)
        result_idx = [i for i in indices[0] if i != track_idx][:n]
        return self.df.iloc[result_idx][["track_name", "artists", "track_genre", "popularity"]].to_dict("records")
