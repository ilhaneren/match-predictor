"""Neural Network (sklearn MLPRegressor) ile 4 ayri Poisson regresyonu.

XGBoost'a paralel mimari — ayni hedefler (h1_h, h1_a, h2_h, h2_a) ve ayni feature seti.
Ensemble ya da production karsilastirma icin.

Not: sklearn MLPRegressor Poisson loss desteklemez (squared error). y'leri sqrt
transform ile yaklasik Poisson davranisi saglariz, predict sonrasi y^2 ile geri.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from src.features.build import FEATURE_PATH
from src.models.xgb_train import (
    ALL_SEASONS, EXTRA_TARGETS, TARGETS, TIME_WEIGHT_XI, feature_columns,
)

MODEL_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "nn_models.pkl"

# MLP hyperparams (basit ve sağlam)
HIDDEN_LAYERS = (128, 64, 32)
LEARNING_RATE = 0.001
MAX_ITER = 200
BATCH_SIZE = 256
EARLY_STOPPING_PATIENCE = 15


def train_one_nn(X_tr, y_tr, X_val, y_val, target: str, sample_weight=None):
    """Tek bir target icin MLP egit. sqrt transform Poisson benzeri."""
    # sqrt transform — Poisson variance = mean, sqrt sonrasi sabit variance
    y_tr_t = np.sqrt(np.maximum(y_tr, 0))
    y_val_t = np.sqrt(np.maximum(y_val, 0))

    model = MLPRegressor(
        hidden_layer_sizes=HIDDEN_LAYERS,
        activation="relu",
        solver="adam",
        learning_rate_init=LEARNING_RATE,
        batch_size=BATCH_SIZE,
        max_iter=MAX_ITER,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=EARLY_STOPPING_PATIENCE,
        random_state=42,
        verbose=False,
    )
    # MLPRegressor sample_weight kabul etmez — atla
    model.fit(X_tr, y_tr_t)
    val_pred_t = model.predict(X_val)
    val_pred = np.maximum(val_pred_t, 0) ** 2
    val_mse = float(np.mean((val_pred - y_val) ** 2))
    print(f"  {target}: n_iter={model.n_iter_}  val MSE={val_mse:.4f}")
    return model


def train_nn_models(df: pd.DataFrame, seasons: tuple[str, ...],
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

    feat_cols = feature_columns(df)
    print(f"NN egitim: {len(tr)} mac, val: {len(vl)} mac, feature: {len(feat_cols)}")

    # NN icin preprocessing
    imputer = SimpleImputer(strategy="median")
    X_tr_raw = tr[feat_cols].values
    X_vl_raw = vl[feat_cols].values
    X_tr_imp = imputer.fit_transform(X_tr_raw)
    X_vl_imp = imputer.transform(X_vl_raw)

    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr_imp)
    X_vl_scaled = scaler.transform(X_vl_imp)

    models = {}
    for tgt in TARGETS:
        print(f"[{tgt}]")
        models[tgt] = train_one_nn(X_tr_scaled, tr[tgt].values,
                                    X_vl_scaled, vl[tgt].values, tgt)

    if with_extras:
        for tgt in EXTRA_TARGETS:
            if tgt not in tr.columns:
                continue
            mask = ~tr[tgt].isna() & ~vl[tgt].isna()
            if mask.sum() < 100:
                continue
            print(f"[{tgt}]")
            tr_m = ~tr[tgt].isna()
            vl_m = ~vl[tgt].isna()
            models[tgt] = train_one_nn(
                X_tr_scaled[tr_m.values], tr.loc[tr_m, tgt].values,
                X_vl_scaled[vl_m.values], vl.loc[vl_m, tgt].values, tgt,
            )

    return {"models": models, "feature_cols": feat_cols,
            "imputer": imputer, "scaler": scaler}


def predict_nn(bundle: dict, X: pd.DataFrame) -> dict:
    """Tum hedefler icin NN tahmini (lambda olarak geri donusum)."""
    X_raw = X[bundle["feature_cols"]].values
    X_imp = bundle["imputer"].transform(X_raw)
    X_scaled = bundle["scaler"].transform(X_imp)
    preds = {}
    for tgt, model in bundle["models"].items():
        p_t = model.predict(X_scaled)
        preds[tgt] = np.maximum(p_t, 0) ** 2
    return preds


def main() -> int:
    df = pd.read_csv(FEATURE_PATH)
    print(f"NN production egitim — sezonlar: {ALL_SEASONS}\n")
    bundle = train_nn_models(df, ALL_SEASONS)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)
    print(f"\nKaydedildi: {MODEL_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
