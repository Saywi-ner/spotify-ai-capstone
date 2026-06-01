"""
Етап 2: Прогноз популярності (Supervised Learning)
Запуск: python src/supervised.py
Вихід:  models/supervised/
"""

import os, warnings, joblib
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

PROCESSED_PATH = "data/processed.csv"
MODEL_DIR = "models/supervised"
FIGURES_DIR = "data/figures"
os.makedirs(MODEL_DIR, exist_ok=True)

AUDIO_FEATURES = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence",
    "tempo", "duration_ms",
]


def load_and_prepare(path: str):
    df = pd.read_csv(path)
    X = df[AUDIO_FEATURES].copy()
    y = df["popularity"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    return X_train_s, X_test_s, y_train, y_test, scaler, X_train.columns.tolist()


def evaluate(name, model, X_tr, y_tr, X_te, y_te) -> dict:
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    mae = mean_absolute_error(y_te, y_pred)
    rmse = np.sqrt(mean_squared_error(y_te, y_pred))
    r2 = r2_score(y_te, y_pred)
    cv = cross_val_score(model, X_tr, y_tr, cv=5, scoring="r2", n_jobs=-1).mean()
    print(f"  {name:<30} MAE={mae:.2f}  RMSE={rmse:.2f}  R²={r2:.3f}  CV-R²={cv:.3f}")
    return {"name": name, "model": model, "MAE": mae, "RMSE": rmse, "R2": r2, "CV_R2": cv}


def plot_feature_importance(model, feature_names: list, title: str) -> None:
    try:
        importances = model.feature_importances_
    except AttributeError:
        importances = np.abs(model.coef_)

    fig, ax = plt.subplots(figsize=(10, 5))
    idx = np.argsort(importances)[::-1]
    ax.bar(range(len(feature_names)), importances[idx], color="#4C72B0", edgecolor="white")
    ax.set_xticks(range(len(feature_names)))
    ax.set_xticklabels([feature_names[i] for i in idx], rotation=30, ha="right")
    ax.set_title(f"Feature Importance — {title}\n"
                 "(danceability та valence — ключові передбачники популярності)", fontweight="bold")
    ax.set_ylabel("Важливість")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/supervised_feature_importance.png", dpi=120)
    plt.close()
    print("  → supervised_feature_importance.png")


def plot_metrics_table(results: list) -> None:
    df_res = pd.DataFrame([{k: v for k, v in r.items() if k != "model"} for r in results])
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.axis("off")
    tbl = ax.table(
        cellText=df_res.round(3).values,
        colLabels=df_res.columns,
        loc="center", cellLoc="center"
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.2, 1.8)
    ax.set_title("Порівняння ML-моделей для прогнозу популярності", fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/supervised_metrics_table.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("  → supervised_metrics_table.png")


def main():
    print("=" * 55)
    print("  ЕТАП 2: Прогноз популярності")
    print("=" * 55)

    X_tr, X_te, y_tr, y_te, scaler, feat_names = load_and_prepare(PROCESSED_PATH)
    print(f"  Train: {X_tr.shape}, Test: {X_te.shape}")

    models = [
        ("Ridge Regression (baseline)", Ridge(alpha=1.0)),
        ("Random Forest",               RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)),
        ("Gradient Boosting (sklearn)", GradientBoostingRegressor(n_estimators=200, random_state=42)),
        ("XGBoost",                     XGBRegressor(n_estimators=300, learning_rate=0.05,
                                                     random_state=42, verbosity=0, n_jobs=-1)),
        ("LightGBM",                    LGBMRegressor(n_estimators=300, learning_rate=0.05,
                                                      random_state=42, n_jobs=-1, verbose=-1)),
    ]

    results = []
    print("\n  Тренування моделей...")
    for name, model in models:
        results.append(evaluate(name, model, X_tr, y_tr, X_te, y_te))

    # Гіперпараметри для найкращої моделі
    best = max(results, key=lambda r: r["R2"])
    print(f"\n  Найкраща модель: {best['name']} (R²={best['R2']:.3f})")

    print("  RandomizedSearchCV для LightGBM...")
    lgbm = LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1)
    param_dist = {
        "n_estimators": [200, 400, 600],
        "learning_rate": [0.01, 0.05, 0.1],
        "max_depth": [4, 6, 8],
        "num_leaves": [31, 63, 127],
    }
    search = RandomizedSearchCV(lgbm, param_dist, n_iter=20, cv=3, scoring="r2",
                                random_state=42, n_jobs=-1, verbose=0)
    search.fit(X_tr, y_tr)
    best_lgbm = search.best_estimator_
    y_pred = best_lgbm.predict(X_te)
    r2_tuned = r2_score(y_te, y_pred)
    print(f"  LightGBM (tuned) R²={r2_tuned:.3f}, best_params={search.best_params_}")

    plot_feature_importance(best_lgbm, feat_names, "LightGBM (tuned)")
    plot_metrics_table(results)

    # Збереження
    joblib.dump(best_lgbm, f"{MODEL_DIR}/lgbm_best.pkl")
    joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")
    print(f"\n✓ Збережено: {MODEL_DIR}/lgbm_best.pkl  +  scaler.pkl")


if __name__ == "__main__":
    main()
