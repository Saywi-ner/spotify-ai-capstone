# 🎵 Spotify AI Capstone

Повноцінна музична AI-система: від EDA до рекомендаційного движка з нейромережами.

## Компоненти системи

| Етап | Модуль | Опис |
|------|--------|------|
| 0 | — | Структура, середовище, README |
| 1 | `src/data_processing.py` | EDA, очищення, статистичні гіпотези |
| 2 | `src/supervised.py` | Прогноз популярності (ML-моделі) |
| 3 | `src/neural_network.py` | MLP-регресор + Autoencoder |
| 4 | `src/clustering.py` | K-Means, DBSCAN, PCA, t-SNE/UMAP |
| 5 | `src/nlp_analysis.py` | TF-IDF аналіз текстових полів |
| 6 | `src/recommender.py` | 3 рекомендаційні системи |
| 7 | `app/streamlit_app.py` | Streamlit-демо |

## Датасет

[Spotify Tracks Dataset (~114k треків, 20 жанрів)](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)

## Встановлення та запуск

```bash
# 1. Клонувати репозиторій
git clone https://github.com/YOUR_USERNAME/spotify-ai-capstone.git
cd spotify-ai-capstone

# 2. Створити віртуальне середовище (Python 3.12)
python3.12 -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate         # Windows

# 3. Встановити залежності
pip install -r requirements.txt

# 4. Завантажити датасет
# Варіант А — через Kaggle CLI (потрібен ~/.kaggle/kaggle.json):
kaggle datasets download maharshipandya/-spotify-tracks-dataset -p data/ --unzip

# Варіант Б — вручну: скачати з Kaggle і покласти як data/dataset.csv

# 5. Запустити пайплайн (по черзі)
python src/data_processing.py   # → data/processed.csv
python src/supervised.py        # → models/supervised/
python src/neural_network.py    # → models/neural/
python src/clustering.py        # → models/clustering/
python src/nlp_analysis.py      # → models/nlp/
python src/recommender.py       # → models/recommender/

# 6. Запустити Streamlit-додаток
streamlit run app/streamlit_app.py
```

## Структура проєкту

```
spotify-ai-capstone/
├── src/                    # Основний код
│   ├── data_processing.py
│   ├── supervised.py
│   ├── neural_network.py
│   ├── clustering.py
│   ├── nlp_analysis.py
│   ├── recommender.py
│   └── recommender_models.py
├── data/                   # Дані (dataset.csv у .gitignore)
├── models/                 # Збережені моделі
│   ├── supervised/
│   ├── neural/
│   └── clustering/
├── notebooks/              # Jupyter-ноутбуки для досліджень
├── app/                    # Streamlit-додаток
│   └── streamlit_app.py
├── tests/
├── REPORT.md
├── requirements.txt
├── .gitignore
└── README.md
```

## Результати (короткий огляд)

- **Найкраща ML-модель**: LightGBM (R² ≈ 0.27)
- **Кластерів знайдено**: 8 (K-Means, silhouette ≈ 0.21)
- **Рекомендаційні системи**: Content-Based, Cluster-Based, Hybrid (AE + TF-IDF)

## Звіт

Детальні відповіді на всі питання → [`REPORT.md`](REPORT.md)
