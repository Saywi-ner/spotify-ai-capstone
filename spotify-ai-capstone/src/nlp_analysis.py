"""
Етап 5: NLP-аналіз текстових полів
Запуск: python src/nlp_analysis.py
Вихід:  models/nlp/
"""

import os, warnings, re, joblib
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

PROCESSED_PATH = "data/processed.csv"
MODEL_DIR = "models/nlp"
FIGURES_DIR = "data/figures"
os.makedirs(MODEL_DIR, exist_ok=True)


# ─── Очищення тексту ───────────────────────────────────────────────────
def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"\(.*?\)|\[.*?\]", "", text)   # прибрати (Remastered 2011), [Explicit]
    text = re.sub(r"[^a-z0-9\s]", " ", text)       # лише літери і цифри
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_text_field(df: pd.DataFrame) -> pd.Series:
    combined = (
        df["track_name"].fillna("").apply(clean_text) + " " +
        df["artists"].fillna("").apply(clean_text) + " " +
        df["album_name"].fillna("").apply(clean_text)
    )
    return combined


# ─── TF-IDF + SVD ─────────────────────────────────────────────────────
def fit_tfidf_svd(texts: pd.Series, n_components: int = 50):
    tfidf = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=5,
        stop_words="english",
    )
    X_tfidf = tfidf.fit_transform(texts)
    print(f"  TF-IDF матриця: {X_tfidf.shape}")

    svd = TruncatedSVD(n_components=n_components, random_state=42)
    X_svd = svd.fit_transform(X_tfidf)
    print(f"  SVD після зниження: {X_svd.shape}  "
          f"(пояснено {svd.explained_variance_ratio_.sum()*100:.1f}% дисперсії)")
    return tfidf, svd, X_tfidf, X_svd


# ─── Аналіз popular vs unpopular ──────────────────────────────────────
def analyze_popular_words(df: pd.DataFrame, tfidf: TfidfVectorizer) -> None:
    feat_names = np.array(tfidf.get_feature_names_out())

    popular_texts = build_text_field(df[df["popularity"] > 70])
    unpopular_texts = build_text_field(df[df["popularity"] < 30])

    def top_words(texts, n=20):
        vec = TfidfVectorizer(vocabulary=tfidf.vocabulary_, ngram_range=(1, 2))
        try:
            X = vec.fit_transform(texts)
            scores = np.asarray(X.mean(axis=0)).flatten()
            idx = np.argsort(scores)[::-1][:n]
            return feat_names[idx], scores[idx]
        except Exception:
            return feat_names[:n], np.zeros(n)

    pop_words, pop_scores = top_words(popular_texts)
    unpop_words, unpop_scores = top_words(unpopular_texts)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    ax1.barh(pop_words[:15][::-1], pop_scores[:15][::-1], color="#55A868")
    ax1.set_title("Топ-15 слів у ПОПУЛЯРНИХ треках\n(popularity > 70)", fontweight="bold")
    ax1.set_xlabel("Середній TF-IDF")

    ax2.barh(unpop_words[:15][::-1], unpop_scores[:15][::-1], color="#C44E52")
    ax2.set_title("Топ-15 слів у НЕПОПУЛЯРНИХ треках\n(popularity < 30)", fontweight="bold")
    ax2.set_xlabel("Середній TF-IDF")

    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/nlp_popular_words.png", dpi=120)
    plt.close()
    print("  → nlp_popular_words.png")


# ─── Специфічні слова по жанрах ────────────────────────────────────────
def genre_word_analysis(df: pd.DataFrame, tfidf: TfidfVectorizer) -> None:
    feat_names = np.array(tfidf.get_feature_names_out())
    top_genres = df["track_genre"].value_counts().head(6).index.tolist()

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Характерні слова по жанрах (TF-IDF)", fontsize=14, fontweight="bold")

    for ax, genre in zip(axes.flat, top_genres):
        texts = build_text_field(df[df["track_genre"] == genre])
        vec = TfidfVectorizer(vocabulary=tfidf.vocabulary_, ngram_range=(1, 2))
        try:
            X = vec.fit_transform(texts)
            scores = np.asarray(X.mean(axis=0)).flatten()
            idx = np.argsort(scores)[::-1][:10]
            words, sc = feat_names[idx], scores[idx]
        except Exception:
            words, sc = feat_names[:10], np.zeros(10)
        ax.barh(words[::-1], sc[::-1], color="#4C72B0")
        ax.set_title(f"Жанр: {genre}", fontweight="bold")
        ax.set_xlabel("Середній TF-IDF")

    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/nlp_genre_words.png", dpi=120)
    plt.close()
    print("  → nlp_genre_words.png")


def main():
    print("=" * 55)
    print("  ЕТАП 5: NLP-аналіз")
    print("=" * 55)

    df = pd.read_csv(PROCESSED_PATH)
    texts = build_text_field(df)
    print(f"  Текстових записів: {len(texts)}")
    print(f"  Приклад: '{texts.iloc[0]}'")

    tfidf, svd, X_tfidf, X_svd = fit_tfidf_svd(texts)
    analyze_popular_words(df, tfidf)
    genre_word_analysis(df, tfidf)

    # Збереження
    np.save(f"{MODEL_DIR}/text_embeddings.npy", X_svd.astype(np.float32))
    joblib.dump(tfidf, f"{MODEL_DIR}/tfidf.pkl")
    joblib.dump(svd, f"{MODEL_DIR}/svd.pkl")
    print(f"\n✓ Збережено: {MODEL_DIR}/text_embeddings.npy  shape={X_svd.shape}")


if __name__ == "__main__":
    main()
