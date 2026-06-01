"""
run_pipeline.py — запускає всі етапи послідовно.
Використання: python run_pipeline.py
"""
import subprocess
import sys

STAGES = [
    ("Етап 1: Обробка даних",         ["python", "src/data_processing.py"]),
    ("Етап 2: ML-прогноз",             ["python", "src/supervised.py"]),
    ("Етап 3: Нейромережі",            ["python", "src/neural_network.py"]),
    ("Етап 4: Кластеризація",           ["python", "src/clustering.py"]),
    ("Етап 5: NLP-аналіз",             ["python", "src/nlp_analysis.py"]),
    ("Етап 6: Рекомендаційна система", ["python", "src/recommender.py"]),
]

if __name__ == "__main__":
    print("=" * 60)
    print("  SPOTIFY AI CAPSTONE — Повний пайплайн")
    print("=" * 60)

    for name, cmd in STAGES:
        print(f"\n{'─'*60}")
        print(f"  ▶  {name}")
        print(f"{'─'*60}")
        result = subprocess.run(cmd, check=False)
        if result.returncode != 0:
            print(f"  ⚠  Помилка на етапі '{name}'. Перевірте логи вище.")
            if input("  Продовжити? (y/n): ").strip().lower() != "y":
                sys.exit(1)

    print("\n" + "=" * 60)
    print("  ✓ Пайплайн завершено!")
    print("  Запуск Streamlit-додатку:")
    print("    streamlit run app/streamlit_app.py")
    print("=" * 60)
