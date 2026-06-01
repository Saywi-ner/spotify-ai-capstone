"""
Етап 3: Нейромережі (PyTorch CPU — без AVX вимог)
  A) MLP-регресор
  B) Autoencoder для embeddings
Запуск: python src/neural_network.py
"""

import os, warnings, joblib
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random

random.seed(42)
np.random.seed(42)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)

PROCESSED_PATH = "data/processed.csv"
MODEL_DIR = "models/neural"
FIGURES_DIR = "data/figures"
os.makedirs(MODEL_DIR, exist_ok=True)

AUDIO_FEATURES = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence",
    "tempo", "duration_ms",
]

DEVICE = torch.device("cpu")


def load_data():
    df = pd.read_csv(PROCESSED_PATH)
    X = df[AUDIO_FEATURES].values.astype(np.float32)
    y = df["popularity"].values.astype(np.float32)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return train_test_split(X_scaled, y, test_size=0.2, random_state=42), scaler, df


# ─── A: MLP ──────────────────────────────────────────────────────────
class MLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(), nn.BatchNorm1d(256), nn.Dropout(0.3),
            nn.Linear(256, 128),       nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.25),
            nn.Linear(128, 64),        nn.ReLU(), nn.BatchNorm1d(64),  nn.Dropout(0.2),
            nn.Linear(64, 1),
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(X_tr, X_te, y_tr, y_te):
    print("\n  [A] MLP-регресор (PyTorch)")

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr.values if hasattr(y_tr, 'values') else y_tr, dtype=torch.float32)
    X_te_t = torch.tensor(X_te, dtype=torch.float32)
    y_te_t = torch.tensor(y_te.values if hasattr(y_te, 'values') else y_te, dtype=torch.float32)

    loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=256, shuffle=True)

    model = MLP(X_tr.shape[1]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion = nn.MSELoss()

    train_losses, val_losses = [], []
    best_val, patience, best_state = float("inf"), 0, None

    print(f"  Параметрів: {sum(p.numel() for p in model.parameters()):,}")
    for epoch in range(150):
        model.train()
        ep_loss = 0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            ep_loss += loss.item() * len(xb)
        ep_loss /= len(X_tr_t)

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_te_t), y_te_t).item()
        scheduler.step(val_loss)

        train_losses.append(ep_loss)
        val_losses.append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if patience >= 10:
            print(f"  Early stopping на епосі {epoch+1}")
            break
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:3d} | train_loss={ep_loss:.4f} | val_loss={val_loss:.4f}")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        y_pred = model(X_te_t).numpy()

    r2   = r2_score(y_te, y_pred)
    mae  = mean_absolute_error(y_te, y_pred)
    rmse = np.sqrt(mean_squared_error(y_te, y_pred))
    print(f"\n  MLP → R²={r2:.3f}  MAE={mae:.2f}  RMSE={rmse:.2f}")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(train_losses, label="Train Loss", color="#4C72B0")
    ax.plot(val_losses,   label="Val Loss",   color="#DD8452")
    ax.set_title("MLP: Крива навчання\n(зближення кривих = немає overfitting)", fontweight="bold")
    ax.set_xlabel("Епоха"); ax.set_ylabel("MSE Loss"); ax.legend()
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/nn_mlp_loss.png", dpi=120)
    plt.close()
    print("  → nn_mlp_loss.png")

    torch.save(model.state_dict(), f"{MODEL_DIR}/mlp_regressor.pt")
    return model, r2


# ─── B: Autoencoder ──────────────────────────────────────────────────
class Autoencoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32), nn.ReLU(),
            nn.Linear(32, 16),        nn.ReLU(),
            nn.Linear(16, 8),
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 16),         nn.ReLU(),
            nn.Linear(16, 32),        nn.ReLU(),
            nn.Linear(32, input_dim),
        )
    def forward(self, x):
        return self.decoder(self.encoder(x))

    def encode(self, x):
        return self.encoder(x)


def train_autoencoder(X_tr, X_te):
    print("\n  [B] Autoencoder (PyTorch)")

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    X_te_t = torch.tensor(X_te, dtype=torch.float32)
    loader  = DataLoader(TensorDataset(X_tr_t), batch_size=256, shuffle=True)

    model     = Autoencoder(X_tr.shape[1]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    train_losses, val_losses = [], []
    best_val, patience, best_state = float("inf"), 0, None

    for epoch in range(200):
        model.train()
        ep_loss = 0
        for (xb,) in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), xb)
            loss.backward()
            optimizer.step()
            ep_loss += loss.item() * len(xb)
        ep_loss /= len(X_tr_t)

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_te_t), X_te_t).item()

        train_losses.append(ep_loss)
        val_losses.append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if patience >= 15:
            print(f"  Early stopping на епосі {epoch+1}")
            break
        if (epoch + 1) % 20 == 0:
            print(f"  Epoch {epoch+1:3d} | val_loss={val_loss:.4f}")

    model.load_state_dict(best_state)
    print(f"\n  Reconstruction MSE (test): {best_val:.4f}")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(train_losses, label="Train", color="#4C72B0")
    ax.plot(val_losses,   label="Val",   color="#DD8452")
    ax.set_title("Autoencoder: Крива навчання", fontweight="bold")
    ax.set_xlabel("Епоха"); ax.set_ylabel("MSE Loss"); ax.legend()
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/nn_ae_loss.png", dpi=120)
    plt.close()
    print("  → nn_ae_loss.png")

    torch.save(model.state_dict(), f"{MODEL_DIR}/autoencoder.pt")
    return model


def main():
    print("=" * 55)
    print("  ЕТАП 3: Нейромережі (PyTorch)")
    print("=" * 55)

    (X_tr, X_te, y_tr, y_te), scaler, df = load_data()
    print(f"  Train: {X_tr.shape}, Test: {X_te.shape}")

    _, mlp_r2 = train_mlp(X_tr, X_te, y_tr, y_te)

    ae_model = train_autoencoder(X_tr, X_te)

    # Embeddings для всіх треків
    X_all = torch.tensor(
        scaler.transform(df[AUDIO_FEATURES].values.astype(np.float32)),
        dtype=torch.float32
    )
    ae_model.eval()
    with torch.no_grad():
        embeddings = ae_model.encode(X_all).numpy()

    np.save(f"{MODEL_DIR}/audio_embeddings.npy", embeddings)
    print(f"  Embeddings: shape={embeddings.shape}")
    joblib.dump(scaler, f"{MODEL_DIR}/nn_scaler.pkl")

    print(f"\n✓ MLP R²={mlp_r2:.3f}")
    print(f"✓ Збережено в {MODEL_DIR}/")


if __name__ == "__main__":
    main()