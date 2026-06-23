"""PyTorch MLP — gercek Poisson NLL loss ile 4 ayri regressor.

XGBoost'un count:poisson objective'inin NN versiyonu.
exp(linear output) ile lambda > 0 garantili. Time-weighting sample_weight.
"""
from __future__ import annotations

import copy
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.features.build import FEATURE_PATH
from src.models.xgb_train import (
    ALL_SEASONS, EXTRA_TARGETS, TARGETS, TIME_WEIGHT_XI, feature_columns,
)

MODEL_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "nn_torch_models.pkl"


class PoissonMLP(nn.Module):
    """exp(linear) head garanti pozitif lambda."""
    def __init__(self, n_features: int, hidden=(128, 64, 32), dropout: float = 0.2):
        super().__init__()
        layers = []
        in_dim = n_features
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return torch.exp(self.net(x).clamp(min=-10, max=5)).squeeze(-1)


def poisson_nll(lam: torch.Tensor, y: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
    """Poisson negative log-likelihood. log(y!) sabit, atildi (optimization etkilemez)."""
    nll = lam - y * torch.log(lam + 1e-10)
    if w is not None:
        return (w * nll).mean()
    return nll.mean()


def train_one_torch(X_tr, y_tr, X_val, y_val, target: str,
                     sample_weight=None, sample_weight_val=None,
                     hidden=(128, 64, 32), lr=0.001, batch_size=256,
                     max_epochs=50, patience=8):
    torch.manual_seed(42)
    device = "cpu"
    X_tr_t = torch.from_numpy(X_tr.astype(np.float32)).to(device)
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    X_val_t = torch.from_numpy(X_val.astype(np.float32)).to(device)
    y_val_t = torch.from_numpy(y_val.astype(np.float32)).to(device)
    w_tr_t = (torch.from_numpy(sample_weight.astype(np.float32)).to(device)
              if sample_weight is not None else None)

    model = PoissonMLP(X_tr.shape[1], hidden=hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    n = len(X_tr)
    best_val = float("inf")
    patience_count = 0
    best_state = None

    for epoch in range(max_epochs):
        model.train()
        idx = torch.randperm(n)
        for i in range(0, n, batch_size):
            batch = idx[i:i + batch_size]
            lam = model(X_tr_t[batch])
            w = w_tr_t[batch] if w_tr_t is not None else None
            loss = poisson_nll(lam, y_tr_t[batch], w)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            lam_val = model(X_val_t)
            val_loss = poisson_nll(lam_val, y_val_t).item()

        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"  {target}: epoch={epoch+1}  val NLL={best_val:.4f}")
    return model


def train_torch_models(df: pd.DataFrame, seasons: tuple[str, ...],
                        with_extras: bool = True) -> dict:
    df = df.copy()
    df["match_date"] = pd.to_datetime(df["match_date"])
    df["h1_h"] = df["hthg"]
    df["h1_a"] = df["htag"]
    df["h2_h"] = df["fthg"] - df["hthg"]
    df["h2_a"] = df["ftag"] - df["htag"]
    if with_extras and "hc" in df.columns and "ac" in df.columns:
        df["total_corners"] = df["hc"].fillna(0) + df["ac"].fillna(0)
    if with_extras and all(c in df.columns for c in ("hy", "ay", "hr", "ar")):
        df["total_cards"] = (df["hy"].fillna(0) + df["ay"].fillna(0)
                             + 2 * df["hr"].fillna(0) + 2 * df["ar"].fillna(0))

    train = df[df["season"].isin(seasons)].sort_values("match_date").reset_index(drop=True)
    cutoff = int(0.9 * len(train))
    tr = train.iloc[:cutoff]
    vl = train.iloc[cutoff:]

    # Time-weighting
    ref_date = train["match_date"].max()
    tr_w = np.exp(-TIME_WEIGHT_XI * (ref_date - tr["match_date"]).dt.days.values)

    feat_cols = feature_columns(df)
    print(f"PyTorch MLP egitim: {len(tr)} mac, val: {len(vl)} mac, feature: {len(feat_cols)}")

    imputer = SimpleImputer(strategy="median")
    X_tr = imputer.fit_transform(tr[feat_cols].values)
    X_vl = imputer.transform(vl[feat_cols].values)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr).astype(np.float32)
    X_vl = scaler.transform(X_vl).astype(np.float32)

    models = {}
    for tgt in TARGETS:
        print(f"[{tgt}]")
        models[tgt] = train_one_torch(
            X_tr, tr[tgt].values, X_vl, vl[tgt].values, tgt,
            sample_weight=tr_w,
        )

    if with_extras:
        for tgt in EXTRA_TARGETS:
            if tgt not in tr.columns:
                continue
            mask_tr = ~tr[tgt].isna()
            mask_vl = ~vl[tgt].isna()
            if mask_tr.sum() < 100:
                continue
            print(f"[{tgt}]")
            models[tgt] = train_one_torch(
                X_tr[mask_tr.values], tr.loc[mask_tr, tgt].values,
                X_vl[mask_vl.values], vl.loc[mask_vl, tgt].values, tgt,
                sample_weight=tr_w[mask_tr.values],
            )

    return {"models": models, "feature_cols": feat_cols,
            "imputer": imputer, "scaler": scaler}


def predict_torch(bundle: dict, X: pd.DataFrame) -> dict:
    X_raw = X[bundle["feature_cols"]].values
    X_imp = bundle["imputer"].transform(X_raw)
    X_scaled = bundle["scaler"].transform(X_imp).astype(np.float32)
    X_t = torch.from_numpy(X_scaled)
    preds = {}
    for tgt, model in bundle["models"].items():
        model.eval()
        with torch.no_grad():
            preds[tgt] = model(X_t).numpy()
    return preds


def train_nn_meta(bundle: dict, df: pd.DataFrame, seasons: tuple[str, ...]) -> dict:
    """NN base lambda + odds + ratings -> Logistic Regression 1X2 meta.
    class_weight='balanced' ile berabere bias'i duzeltildi.
    Walking-forward: overall %48.48 (eskiden %51.66) ama D recall %35.5 (eskiden %1.5)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from src.models.meta_stacking import build_meta_features

    df = df.copy()
    df["match_date"] = pd.to_datetime(df["match_date"])
    train_df = df[df["season"].isin(seasons)].reset_index(drop=True)
    nn_preds = predict_torch(bundle, train_df)
    meta_X = build_meta_features(train_df, nn_preds)

    scaler = StandardScaler()
    X_scaled = np.ascontiguousarray(scaler.fit_transform(meta_X))
    # D x1.3 orta yol: overall 49.84%, D recall 24.6% (eski None: %1.5)
    meta = LogisticRegression(max_iter=2000, C=1.0,
                               class_weight={"H": 1.0, "D": 1.3, "A": 1.0})
    meta.fit(X_scaled, train_df["ftr"].values)
    train_acc = meta.score(X_scaled, train_df["ftr"].values)
    print(f"NN meta 1X2 (D x1.3): egitim accuracy = {train_acc*100:.2f}%")
    return {"nn_meta_1x2": meta, "nn_meta_scaler": scaler}


def main() -> int:
    df = pd.read_csv(FEATURE_PATH)
    print(f"PyTorch NN production egitim — sezonlar: {ALL_SEASONS}\n")
    bundle = train_torch_models(df, ALL_SEASONS, with_extras=False)

    print("\nNN-based meta-stacking 1X2 LR egitiliyor...")
    nn_meta = train_nn_meta(bundle, df, ALL_SEASONS)
    bundle.update(nn_meta)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)
    print(f"\nKaydedildi: {MODEL_PATH}")
    print("Pickle iceriği: NN base 4-target Poisson + NN meta LR 1X2 + scaler/imputer")
    return 0


if __name__ == "__main__":
    sys.exit(main())
