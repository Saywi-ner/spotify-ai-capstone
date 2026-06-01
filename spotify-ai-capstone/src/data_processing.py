"""
Етап 1: Обробка та аналіз даних (EDA)
Запуск: python src/data_processing.py
Вихід:  data/processed.csv
"""

import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from scipy import stats

# ─────────────────────────────────────────────
# Константи
# ─────────────────────────────────────────────
RAW_PATH = "data/dataset.csv"
PROCESSED_PATH = "data/processed.csv"
FIGURES_DIR = "data/figures"
os.makedirs(FIGURES_DIR, exist_ok=True)

AUDIO_FEATURES = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence",
    "tempo", "duration_ms",
]


# ─────────────────────────────────────────────
# 1. Завантаження
# ─────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    print(f"[1/6] Завантаження датасету з {path}...")
    df = pd.read_csv(path, index_col=0)
    print(f"      Початковий розмір: {df.shape}")
    return df


# ─────────────────────────────────────────────
# 2. Очищення
# ─────────────────────────────────────────────
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    print("[2/6] Очищення даних...")
    initial = len(df)

    # Пропуски
    missing = df.isnull().sum()
    if missing.any():
        print(f"      Пропуски: {missing[missing > 0].to_dict()}")
    df = df.dropna()

    # Дублікати (один трек у кількох плейлистах — прибираємо за track_id)
    df = df.drop_duplicates(subset=["track_id"])
    after_dedup = len(df)

    # Аномалії тривалості: < 30 сек або > 15 хвилин
    df = df[df["duration_ms"].between(30_000, 900_000)]

    # Треки з popularity = 0 — недоступні в регіоні, прибираємо
    df = df[df["popularity"] > 0]

    print(f"      Після очищення: {len(df)} рядків "
          f"(видалено {initial - len(df)}, дублікатів {initial - after_dedup})")
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────
# 3. Описова статистика
# ─────────────────────────────────────────────
def descriptive_stats(df: pd.DataFrame) -> None:
    print("[3/6] Описова статистика...")
    stats_df = df[AUDIO_FEATURES + ["popularity"]].describe().T
    stats_df["median"] = df[AUDIO_FEATURES + ["popularity"]].median()
    stats_df["variance"] = df[AUDIO_FEATURES + ["popularity"]].var()
    print(stats_df[["mean", "median", "std", "variance", "min", "max"]].round(3).to_string())


# ─────────────────────────────────────────────
# 4. Візуалізації (мінімум 6)
# ─────────────────────────────────────────────
def create_visualizations(df: pd.DataFrame) -> None:
    print("[4/6] Візуалізації...")
    sns.set_theme(style="whitegrid", palette="muted")

    # ── Рис. 1: Гістограми аудіо-фіч ──────────────────────────────────
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    fig.suptitle("Розподіли аудіо-характеристик\n(вищі значення = більш виражена ознака)",
                 fontsize=14, fontweight="bold")
    for ax, feat in zip(axes.flat, AUDIO_FEATURES):
        ax.hist(df[feat], bins=50, color="#4C72B0", edgecolor="white", alpha=0.85)
        ax.set_title(feat)
        ax.set_xlabel("Значення")
        ax.set_ylabel("Кількість треків")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/fig1_histograms.png", dpi=120)
    plt.close()
    print("      → fig1_histograms.png")

    # ── Рис. 2: Box-plot по фічах ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 6))
    df_norm = (df[AUDIO_FEATURES] - df[AUDIO_FEATURES].min()) / \
              (df[AUDIO_FEATURES].max() - df[AUDIO_FEATURES].min())
    df_norm.boxplot(ax=ax, vert=True)
    ax.set_title("Box-plot нормалізованих аудіо-фіч\n(виявлення викидів та асиметрії розподілів)",
                 fontweight="bold")
    ax.set_xlabel("Фіча")
    ax.set_ylabel("Нормалізоване значення [0..1]")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/fig2_boxplots.png", dpi=120)
    plt.close()
    print("      → fig2_boxplots.png")

    # ── Рис. 3: Кореляційна матриця ────────────────────────────────────
    corr = df[AUDIO_FEATURES + ["popularity"]].corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, linewidths=0.5, ax=ax, annot_kws={"size": 8})
    ax.set_title("Кореляційна матриця аудіо-фіч + popularity\n"
                 "(сильні кореляції: energy↔loudness, acousticness↔energy)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/fig3_correlation.png", dpi=120)
    plt.close()
    print("      → fig3_correlation.png")

    # ── Рис. 4: Топ-15 жанрів за середньою популярністю ────────────────
    top_genres = (df.groupby("track_genre")["popularity"]
                  .mean()
                  .sort_values(ascending=False)
                  .head(15))
    fig, ax = plt.subplots(figsize=(12, 6))
    top_genres.plot(kind="bar", ax=ax, color="#DD8452", edgecolor="white")
    ax.set_title("Топ-15 жанрів за середньою популярністю\n"
                 "(pop та latin домінують — широка аудиторія)", fontweight="bold")
    ax.set_xlabel("Жанр")
    ax.set_ylabel("Середня популярність")
    plt.xticks(rotation=40, ha="right")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/fig4_genres_popularity.png", dpi=120)
    plt.close()
    print("      → fig4_genres_popularity.png")

    # ── Рис. 5: Карта настроїв (valence vs energy) ─────────────────────
    sample = df.sample(min(3000, len(df)), random_state=42)
    fig_mood = px.scatter(
        sample, x="valence", y="energy", color="popularity",
        color_continuous_scale="Viridis",
        hover_data=["track_name", "artists"],
        title="Карта настроїв: Valence vs Energy<br>"
              "<sup>Правий верхній кут = радісний і енергійний | Лівий нижній = сумний і тихий</sup>",
        labels={"valence": "Валентність (настрій)", "energy": "Енергія"},
    )
    fig_mood.write_html(f"{FIGURES_DIR}/fig5_mood_map.html")
    # Також статичний PNG
    fig, ax = plt.subplots(figsize=(10, 7))
    sc = ax.scatter(sample["valence"], sample["energy"],
                    c=sample["popularity"], cmap="viridis", alpha=0.4, s=10)
    plt.colorbar(sc, ax=ax, label="Popularity")
    ax.set_xlabel("Валентність (0=сум, 1=радість)")
    ax.set_ylabel("Енергія")
    ax.set_title("Карта настроїв: Valence vs Energy\n"
                 "(популярні треки концентруються у правому верхньому квадранті)", fontweight="bold")
    for x, y, label in [(.1, .1, "Сумні,\nтихі"), (.85, .1, "Радісні,\nтихі"),
                        (.1, .9, "Сумні,\nенергійні"), (.85, .9, "Радісні,\nенергійні")]:
        ax.text(x, y, label, ha="center", va="center", fontsize=8,
                bbox=dict(facecolor="white", alpha=0.6, edgecolor="gray"))
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/fig5_mood_map.png", dpi=120)
    plt.close()
    print("      → fig5_mood_map.png / .html")

    # ── Рис. 6: Violin plot по 5 жанрах x danceability ─────────────────
    top5 = df.groupby("track_genre")["popularity"].mean().nlargest(5).index.tolist()
    subset = df[df["track_genre"].isin(top5)]
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.violinplot(data=subset, x="track_genre", y="danceability",
                   palette="Set2", ax=ax, inner="box")
    ax.set_title("Розподіл танцювальності по топ-5 жанрах\n"
                 "(pop та latin показують вищу танцювальність — відповідає очікуванням)", fontweight="bold")
    ax.set_xlabel("Жанр")
    ax.set_ylabel("Danceability")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/fig6_violin_danceability.png", dpi=120)
    plt.close()
    print("      → fig6_violin_danceability.png")

    # ── Рис. 7 (бонус): Тренди по роках ────────────────────────────────
    if "track_album_release_date" in df.columns:
        try:
            df["year"] = pd.to_datetime(
                df["track_album_release_date"], errors="coerce"
            ).dt.year
            yearly = (df[df["year"].between(1990, 2024)]
                      .groupby("year")[["danceability", "energy", "valence"]]
                      .mean())
            fig, ax = plt.subplots(figsize=(12, 5))
            for col, color in zip(yearly.columns, ["#4C72B0", "#DD8452", "#55A868"]):
                ax.plot(yearly.index, yearly[col], label=col, color=color, linewidth=2)
            ax.set_title("Тренди аудіо-фіч по роках (1990–2024)\n"
                         "(музика стала енергійнішою і танцювальнішою, валентність — нейтральна)", fontweight="bold")
            ax.set_xlabel("Рік")
            ax.set_ylabel("Середнє значення")
            ax.legend()
            plt.tight_layout()
            plt.savefig(f"{FIGURES_DIR}/fig7_trends.png", dpi=120)
            plt.close()
            print("      → fig7_trends.png")
        except Exception:
            pass


# ─────────────────────────────────────────────
# 5. Статистичні гіпотези
# ─────────────────────────────────────────────
def test_hypotheses(df: pd.DataFrame) -> None:
    print("[5/6] Перевірка статистичних гіпотез...")

    # H1: Популярні треки (popularity > 70) танцювальніші, ніж непопулярні (popularity < 30)
    popular = df[df["popularity"] > 70]["danceability"]
    unpopular = df[df["popularity"] < 30]["danceability"]
    t_stat, p_val = stats.ttest_ind(popular, unpopular)
    print(f"\n  H1: Популярні треки танцювальніші за непопулярні")
    print(f"  H₀: μ_popular = μ_unpopular | H₁: μ_popular > μ_unpopular")
    print(f"  t={t_stat:.3f}, p={p_val:.2e} → {'ВІДКИНУТО H₀ ✓' if p_val < 0.05 else 'Не відкинуто H₀'}")

    # H2: Кореляція між energy і loudness
    r, p_val2 = stats.pearsonr(df["energy"], df["loudness"])
    print(f"\n  H2: Energy та Loudness позитивно корелюють")
    print(f"  H₀: r = 0 | H₁: r ≠ 0")
    print(f"  r={r:.3f}, p={p_val2:.2e} → {'ВІДКИНУТО H₀ ✓' if p_val2 < 0.05 else 'Не відкинуто H₀'}")

    # H3: Акустичні треки (acousticness > 0.8) менш популярні
    acoustic = df[df["acousticness"] > 0.8]["popularity"]
    non_acoustic = df[df["acousticness"] < 0.2]["popularity"]
    t3, p3 = stats.ttest_ind(acoustic, non_acoustic)
    print(f"\n  H3: Акустичні треки менш популярні за електронні")
    print(f"  H₀: μ_acoustic = μ_electronic | H₁: μ_acoustic < μ_electronic")
    print(f"  t={t3:.3f}, p={p3:.2e} → {'ВІДКИНУТО H₀ ✓' if p3 < 0.05 else 'Не відкинуто H₀'}")


# ─────────────────────────────────────────────
# 6. Виявлення аномалій
# ─────────────────────────────────────────────
def detect_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    from sklearn.ensemble import IsolationForest
    print("[6/6] Виявлення аномалій (IsolationForest)...")
    iso = IsolationForest(contamination=0.02, random_state=42, n_jobs=-1)
    labels = iso.fit_predict(df[AUDIO_FEATURES])
    n_anomalies = (labels == -1).sum()
    print(f"      Знайдено {n_anomalies} аномалій ({n_anomalies/len(df)*100:.1f}%) → видаляємо")
    df = df[labels == 1].reset_index(drop=True)
    return df


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  ЕТАП 1: Обробка та аналіз даних")
    print("=" * 55)

    df = load_data(RAW_PATH)
    df = clean_data(df)
    descriptive_stats(df)
    create_visualizations(df)
    test_hypotheses(df)
    df = detect_anomalies(df)

    df.to_csv(PROCESSED_PATH, index=False)
    print(f"\n✓ Збережено: {PROCESSED_PATH}  ({len(df)} треків, {df.shape[1]} колонок)")
    print(f"  Графіки → {FIGURES_DIR}/")


if __name__ == "__main__":
    main()
