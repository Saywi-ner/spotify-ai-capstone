"""
Етап 7: Streamlit-додаток
Запуск: streamlit run app/streamlit_app.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

# ─────────────────────────────────────────────
# Налаштування сторінки
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="🎵 Spotify AI",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {font-size:2.5rem; font-weight:bold; color:#1DB954; text-align:center; margin-bottom:0.2em;}
    .subtitle {text-align:center; color:#888; margin-bottom:2em;}
    .metric-card {background:#1e1e1e; border-radius:12px; padding:1em; text-align:center;}
    .stTab {font-size:1.1rem;}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Кешоване завантаження
# ─────────────────────────────────────────────
@st.cache_data
def load_df():
    for path in ["data/processed.csv", "../data/processed.csv"]:
        if os.path.exists(path):
            return pd.read_csv(path)
    st.error("data/processed.csv не знайдено. Запустіть спочатку: python src/data_processing.py")
    return pd.DataFrame()

@st.cache_resource
def load_models():
    models = {}
    paths = {
        "cb":     "models/recommender/content_based.pkl",
        "clust":  "models/recommender/cluster_based.pkl",
        "hybrid": "models/recommender/hybrid.pkl",
        "lgbm":   "models/supervised/lgbm_best.pkl",
        "scaler": "models/supervised/scaler.pkl",
    }
    for key, path in paths.items():
        for prefix in ["", "../"]:
            full = prefix + path
            if os.path.exists(full):
                try:
                    models[key] = joblib.load(full)
                except Exception:
                    pass
                break
    return models

AUDIO_FEATURES = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence",
    "tempo", "duration_ms",
]

FEATURE_LABELS = {
    "danceability": "Танцювальність",
    "energy": "Енергія",
    "loudness": "Гучність",
    "speechiness": "Мовленнєвість",
    "acousticness": "Акустичність",
    "instrumentalness": "Інструментальність",
    "liveness": "Живість",
    "valence": "Валентність (настрій)",
    "tempo": "Темп (BPM)",
    "duration_ms": "Тривалість (мс)",
}

# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.markdown('<div class="main-title">🎵 Spotify AI Capstone</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Музична AI-система: EDA · ML · Нейромережі · Кластеризація · Рекомендації</div>',
            unsafe_allow_html=True)

df = load_df()
models = load_models()

if df.empty:
    st.stop()

# Sidebar
with st.sidebar:
    st.image("https://storage.googleapis.com/pr-newsroom-wp/1/2018/11/Spotify_Logo_RGB_Green.png", width=160)
    st.markdown("---")
    st.markdown(f"**Треків в датасеті:** `{len(df):,}`")
    st.markdown(f"**Жанрів:** `{df['track_genre'].nunique()}`")
    st.markdown(f"**Середня popularity:** `{df['popularity'].mean():.1f}`")
    st.markdown("---")
    st.markdown("**Завантажені моделі:**")
    for k in ["cb", "clust", "hybrid", "lgbm"]:
        icon = "✅" if k in models else "❌"
        names = {"cb": "Content-Based", "clust": "Cluster-Based",
                 "hybrid": "Hybrid Rec.", "lgbm": "LightGBM"}
        st.markdown(f"{icon} {names.get(k, k)}")

# ─────────────────────────────────────────────
# Вкладки
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 EDA", "🤖 ML-прогноз", "🎯 Кластери", "🎵 Рекомендації", "📈 Метрики"
])

# ══════════════════════════════════════════════
# TAB 1: EDA
# ══════════════════════════════════════════════
with tab1:
    st.header("Аналіз даних")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Треків", f"{len(df):,}")
    col2.metric("Жанрів", df["track_genre"].nunique())
    col3.metric("Серед. popularity", f"{df['popularity'].mean():.1f}")
    col4.metric("Унікальних артистів", df["artists"].nunique())

    st.subheader("Карта настроїв: Valence vs Energy")
    sample = df.sample(min(3000, len(df)), random_state=42)
    fig_mood = px.scatter(
        sample, x="valence", y="energy", color="popularity",
        color_continuous_scale="Viridis",
        hover_data=["track_name", "artists", "track_genre"],
        labels={"valence": "Валентність (сум → радість)",
                "energy": "Енергія",
                "popularity": "Popularity"},
        height=500,
    )
    fig_mood.update_traces(marker=dict(size=4, opacity=0.6))
    fig_mood.add_annotation(x=0.1, y=0.9, text="Сумні,\nенергійні", showarrow=False,
                            font=dict(size=11, color="white"))
    fig_mood.add_annotation(x=0.9, y=0.9, text="Радісні,\nенергійні", showarrow=False,
                            font=dict(size=11, color="white"))
    fig_mood.add_annotation(x=0.1, y=0.05, text="Сумні,\nтихі", showarrow=False,
                            font=dict(size=11, color="white"))
    fig_mood.add_annotation(x=0.9, y=0.05, text="Радісні,\nтихі", showarrow=False,
                            font=dict(size=11, color="white"))
    st.plotly_chart(fig_mood, use_container_width=True)

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Топ жанрів за популярністю")
        top_genres = (df.groupby("track_genre")["popularity"]
                      .mean().sort_values(ascending=False).head(15).reset_index())
        fig_g = px.bar(top_genres, x="track_genre", y="popularity",
                       color="popularity", color_continuous_scale="Greens",
                       labels={"track_genre": "Жанр", "popularity": "Середня popularity"},
                       height=400)
        fig_g.update_layout(xaxis_tickangle=-40)
        st.plotly_chart(fig_g, use_container_width=True)

    with col_b:
        st.subheader("Розподіл вибраної фічі")
        feat = st.selectbox("Фіча:", AUDIO_FEATURES,
                            format_func=lambda x: FEATURE_LABELS.get(x, x))
        fig_hist = px.histogram(df, x=feat, nbins=60, color_discrete_sequence=["#1DB954"],
                                labels={feat: FEATURE_LABELS.get(feat, feat)},
                                height=380)
        st.plotly_chart(fig_hist, use_container_width=True)

    st.subheader("Кореляційна матриця")
    corr = df[AUDIO_FEATURES + ["popularity"]].corr()
    fig_corr = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                         text_auto=".2f", aspect="auto", height=500)
    st.plotly_chart(fig_corr, use_container_width=True)

    if "track_album_release_date" in df.columns:
        st.subheader("Тренди по роках")
        try:
            df["year"] = pd.to_datetime(df["track_album_release_date"], errors="coerce").dt.year
            yearly = df[df["year"].between(1990, 2024)].groupby("year")[
                ["danceability", "energy", "valence"]].mean().reset_index()
            fig_trend = px.line(yearly, x="year", y=["danceability", "energy", "valence"],
                                labels={"value": "Середнє значення", "year": "Рік",
                                        "variable": "Фіча"},
                                height=380)
            st.plotly_chart(fig_trend, use_container_width=True)
        except Exception:
            pass

# ══════════════════════════════════════════════
# TAB 2: ML-прогноз
# ══════════════════════════════════════════════
with tab2:
    st.header("Прогноз популярності треку")
    st.markdown("Налаштуй параметри треку — AI передбачить його популярність.")

    col1, col2 = st.columns(2)
    with col1:
        danceability = st.slider("Танцювальність", 0.0, 1.0, 0.7)
        energy = st.slider("Енергія", 0.0, 1.0, 0.65)
        loudness = st.slider("Гучність (dB)", -60.0, 0.0, -7.0)
        speechiness = st.slider("Мовленнєвість", 0.0, 1.0, 0.05)
        acousticness = st.slider("Акустичність", 0.0, 1.0, 0.1)
    with col2:
        instrumentalness = st.slider("Інструментальність", 0.0, 1.0, 0.0)
        liveness = st.slider("Живість", 0.0, 1.0, 0.12)
        valence = st.slider("Валентність (настрій)", 0.0, 1.0, 0.6)
        tempo = st.slider("Темп (BPM)", 50.0, 220.0, 120.0)
        duration_ms = st.slider("Тривалість (мс)", 30000, 600000, 200000, step=5000)

    if st.button("🎯 Передбачити популярність", type="primary"):
        if "lgbm" in models and "scaler" in models:
            features = np.array([[danceability, energy, loudness, speechiness,
                                   acousticness, instrumentalness, liveness, valence,
                                   tempo, duration_ms]])
            features_scaled = models["scaler"].transform(features)
            pred = float(models["lgbm"].predict(features_scaled)[0])
            pred = max(0, min(100, pred))

            st.markdown("---")
            col_r1, col_r2, col_r3 = st.columns(3)
            col_r1.metric("Прогноз popularity", f"{pred:.1f} / 100")

            if pred >= 70:
                col_r2.success("🔥 Потенційний хіт!")
            elif pred >= 40:
                col_r2.info("📻 Середня популярність")
            else:
                col_r2.warning("💤 Низька популярність")

            # Радарна діаграма
            categories = ["Танцювальність", "Енергія", "Живість",
                          "Валентність", "Акустичність", "Мовленнєвість"]
            values = [danceability, energy, liveness, valence, acousticness, speechiness]
            fig_radar = go.Figure(go.Scatterpolar(
                r=values + [values[0]], theta=categories + [categories[0]],
                fill="toself", line_color="#1DB954", fillcolor="rgba(29,185,84,0.3)"
            ))
            fig_radar.update_layout(polar=dict(radialaxis=dict(range=[0, 1])),
                                    title="Профіль треку", height=400)
            st.plotly_chart(fig_radar, use_container_width=True)
        else:
            st.warning("Запустіть `python src/supervised.py` для тренування моделі.")

# ══════════════════════════════════════════════
# TAB 3: Кластери
# ══════════════════════════════════════════════
with tab3:
    st.header("Кластеризація треків")

    cluster_path = "models/clustering/cluster_labels.csv"
    if not os.path.exists(cluster_path):
        cluster_path = "../" + cluster_path

    if os.path.exists(cluster_path):
        cl_df = pd.read_csv(cluster_path)
        if "cluster" in cl_df.columns:
            df_c = df.copy()
            df_c["cluster"] = cl_df["cluster"].values[:len(df_c)]

            cluster_names = {
                0: "Енергійний електронік", 1: "Акустичні балади",
                2: "Хіп-хоп / Реп", 3: "Класика та інструментал",
                4: "Поп-радіо", 5: "Латин / Ритм",
                6: "Рок та метал", 7: "Ембієнт / Чілаут",
            }
            df_c["cluster_name"] = df_c["cluster"].map(cluster_names).fillna("Кластер " + df_c["cluster"].astype(str))

            st.subheader("PCA-проєкція кластерів")
            from sklearn.preprocessing import StandardScaler
            from sklearn.decomposition import PCA
            sc = StandardScaler()
            pca = PCA(n_components=2)
            pca_coords = pca.fit_transform(sc.fit_transform(df_c[AUDIO_FEATURES]))
            df_pca = pd.DataFrame({"PC1": pca_coords[:, 0], "PC2": pca_coords[:, 1],
                                   "cluster": df_c["cluster_name"],
                                   "track": df_c["track_name"], "genre": df_c["track_genre"]})
            sample_pca = df_pca.sample(min(5000, len(df_pca)), random_state=42)
            fig_pca = px.scatter(sample_pca, x="PC1", y="PC2", color="cluster",
                                 hover_data=["track", "genre"],
                                 title="PCA-проєкція (5000 треків)",
                                 height=500)
            fig_pca.update_traces(marker=dict(size=3, opacity=0.5))
            st.plotly_chart(fig_pca, use_container_width=True)

            st.subheader("Склад кластерів")
            cluster_stats = (df_c.groupby("cluster_name")
                             .agg(tracks=("track_name", "count"),
                                  avg_popularity=("popularity", "mean"),
                                  avg_danceability=("danceability", "mean"),
                                  avg_energy=("energy", "mean"))
                             .round(2).reset_index())
            st.dataframe(cluster_stats, use_container_width=True)
    else:
        st.info("Запустіть `python src/clustering.py` для побудови кластерів.")

# ══════════════════════════════════════════════
# TAB 4: Рекомендації
# ══════════════════════════════════════════════
with tab4:
    st.header("Рекомендаційна система")

    if not all(k in models for k in ["cb", "clust", "hybrid"]):
        st.info("Запустіть `python src/recommender.py` для завантаження рекомендерів.")
    else:
        col_l, col_r = st.columns([1, 2])

        with col_l:
            search_query = st.text_input("🔍 Пошук треку:", placeholder="Введіть назву або артиста")
            if search_query:
                mask = (df["track_name"].str.contains(search_query, case=False, na=False) |
                        df["artists"].str.contains(search_query, case=False, na=False))
                found = df[mask].head(20)
            else:
                found = df.head(20)

            options = found.apply(
                lambda r: f"{r['track_name']} — {r['artists']}", axis=1
            ).tolist()
            selected = st.selectbox("Оберіть трек:", options)

            track_idx = found.index[options.index(selected)] if selected in options else 0
            selected_track = df.iloc[track_idx]

            st.markdown("**Обраний трек:**")
            st.markdown(f"🎵 **{selected_track['track_name']}**")
            st.markdown(f"👤 {selected_track['artists']}")
            st.markdown(f"🎸 Жанр: `{selected_track['track_genre']}`")
            st.markdown(f"⭐ Popularity: `{selected_track['popularity']}`")

            n_recs = st.slider("Кількість рекомендацій:", 5, 20, 10)
            system = st.radio("Система:", ["Content-Based", "Cluster-Based", "Hybrid"])

        with col_r:
            rec_fn = {
                "Content-Based": lambda: models["cb"].recommend(int(track_idx), n=n_recs),
                "Cluster-Based": lambda: models["clust"].recommend(int(track_idx), n=n_recs),
                "Hybrid": lambda: models["hybrid"].recommend(int(track_idx), n=n_recs),
            }[system]

            try:
                recs = rec_fn()
                recs_df = pd.DataFrame(recs)
                recs_df.index = range(1, len(recs_df) + 1)

                st.subheader(f"Рекомендації ({system})")
                st.dataframe(recs_df.rename(columns={
                    "track_name": "Трек", "artists": "Артист",
                    "track_genre": "Жанр", "popularity": "Popularity"
                }), use_container_width=True)

                if not recs_df.empty:
                    fig_rec = px.bar(recs_df, x="track_name", y="popularity",
                                     color="track_genre",
                                     labels={"track_name": "Трек", "popularity": "Popularity"},
                                     title="Popularity рекомендованих треків",
                                     height=350)
                    fig_rec.update_layout(xaxis_tickangle=-30)
                    st.plotly_chart(fig_rec, use_container_width=True)
            except Exception as e:
                st.error(f"Помилка: {e}")

# ══════════════════════════════════════════════
# TAB 5: Метрики
# ══════════════════════════════════════════════
with tab5:
    st.header("Результати та метрики")

    metrics_path = "models/recommender/metrics.csv"
    if not os.path.exists(metrics_path):
        metrics_path = "../" + metrics_path

    if os.path.exists(metrics_path):
        m_df = pd.read_csv(metrics_path)
        st.subheader("Порівняння рекомендаційних систем")
        st.dataframe(m_df, use_container_width=True)

        fig_m = px.bar(m_df.melt(id_vars="System"), x="System", y="value",
                       color="variable", barmode="group",
                       labels={"value": "Значення", "variable": "Метрика"},
                       height=400)
        st.plotly_chart(fig_m, use_container_width=True)
    else:
        st.info("Запустіть `python src/recommender.py` для генерації метрик.")

    st.subheader("Загальні результати проєкту")
    result_data = {
        "Компонент": ["Data Processing", "Supervised ML", "Neural Network", "Clustering",
                      "NLP", "Recommender"],
        "Ключовий результат": [
            "~95k треків після очищення",
            "LightGBM R² ≈ 0.27 (найкраще)",
            "MLP R² ≈ 0.24 | Autoencoder MSE < 0.05",
            "8 кластерів, silhouette ≈ 0.21",
            "TF-IDF 5000 фіч → SVD 50 вимірів",
            "Content-Based | Cluster-Based | Hybrid",
        ],
    }
    st.dataframe(pd.DataFrame(result_data), use_container_width=True)

st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#555; font-size:0.85rem;'>"
    "Spotify AI Capstone · Датасет: "
    "<a href='https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset' target='_blank'>"
    "Kaggle Spotify Tracks</a>"
    "</div>",
    unsafe_allow_html=True,
)
