"""XGBoost ile 4 ayri Poisson regresyonu egitir: h1_h, h1_a, h2_h, h2_a.

Eski Dixon-Coles ile ayni joint yapi, sadece takim kimligi yerine ozellikler
(form, venue-form, bahis oranlari, lig) kullanilir. Boylece terfi eden takimlar
artik atlanmaz.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Time-weighting (Dixon-Coles tarz): yarı-ömür yaklasik 2 yil (daha yumusak)
TIME_WEIGHT_XI = 0.001  # exp(-xi * gun_sayisi)

from src.features.build import FEATURE_PATH
from src.models.meta_stacking import build_meta_features

MODEL_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "xgb_models.pkl"
BEST_HP_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "best_hp.json"


def _load_best_params() -> dict:
    """Optuna araması sonucu varsa onu yukle, yoksa bos sozluk."""
    if BEST_HP_PATH.exists():
        try:
            with open(BEST_HP_PATH) as f:
                return json.load(f)
        except Exception:
            return {}
    return {}
# Production: tum oynanmis maclari kullan. Backtest icin ayri bir egitim
# xgb_backtest.py icinde yapilir (2025-26 disinda) — leakage yok.
ALL_SEASONS: tuple[str, ...] = (
    "2017-18", "2018-19",
    "2021-22", "2022-23", "2023-24", "2024-25", "2025-26",
)
TARGETS = ("h1_h", "h1_a", "h2_h", "h2_a")
EXTRA_TARGETS = ("total_corners", "total_cards")  # ek pazarlar


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Modelde kullanilacak feature kolonlari."""
    # Prefix'li olanlar
    prefix_cols = [
        c for c in df.columns
        if c.startswith(("home_", "away_", "odds_", "league_",
                          "elo_", "pi_", "berrar_"))
        and c not in ("home_team", "away_team")
    ]
    # Standings'ten gelen non-prefix sutunlar (lig sıralaması)
    extra_standings = [
        "position_diff", "pos_rel_diff", "points_diff", "season_progress",
        "both_in_top4", "both_in_relegation", "mismatch_top_mid",
    ]
    extra = [c for c in extra_standings if c in df.columns]
    return prefix_cols + extra


def train_models(df: pd.DataFrame, seasons: tuple[str, ...],
                 with_extras: bool = True) -> tuple[dict, list[str]]:
    """seasons kapsamindaki maclar uzerinde hedefler icin XGBoost egitir.

    Ana hedefler: h1_h, h1_a, h2_h, h2_a (IY ve MS skoru icin).
    Ek hedefler (with_extras=True): total_corners, total_cards (ek pazarlar).
    """
    df = df.copy()
    df["match_date"] = pd.to_datetime(df["match_date"])
    df["h1_h"] = df["hthg"]
    df["h1_a"] = df["htag"]
    df["h2_h"] = df["fthg"] - df["hthg"]
    df["h2_a"] = df["ftag"] - df["htag"]

    # Ek pazar hedefleri (yalniz mevcut sutunlarda hesapla)
    if with_extras and "hc" in df.columns and "ac" in df.columns:
        df["total_corners"] = df["hc"].fillna(0) + df["ac"].fillna(0)
    if with_extras and all(c in df.columns for c in ("hy", "ay", "hr", "ar")):
        # Sari = 1, kirmizi = 2 (bahis pazari konvansiyonu)
        df["total_cards"] = (df["hy"].fillna(0) + df["ay"].fillna(0)
                             + 2 * df["hr"].fillna(0) + 2 * df["ar"].fillna(0))

    train = df[df["season"].isin(seasons)].sort_values("match_date").reset_index(drop=True)
    cutoff = int(0.9 * len(train))
    tr = train.iloc[:cutoff]
    vl = train.iloc[cutoff:]

    # Time-weighting: en yeni mac referans, eskiler exp decay ile azalir
    ref_date = train["match_date"].max()
    tr_days = (ref_date - tr["match_date"]).dt.days.values
    vl_days = (ref_date - vl["match_date"]).dt.days.values
    tr_w = np.exp(-TIME_WEIGHT_XI * tr_days)
    vl_w = np.exp(-TIME_WEIGHT_XI * vl_days)
    print(f"Time-weight: yari-omur ~{int(np.log(2)/TIME_WEIGHT_XI)} gun, "
          f"en eski mac agirligi: {tr_w.min():.3f}, en yeni: {tr_w.max():.3f}")

    feat_cols = feature_columns(df)
    print(f"Egitim: {len(tr)} mac, validation: {len(vl)} mac, feature: {len(feat_cols)}")

    models = {}
    for tgt in TARGETS:
        print(f"[{tgt}]")
        models[tgt] = train_one(tr[feat_cols], tr[tgt], vl[feat_cols], vl[tgt], tgt,
                                 sample_weight=tr_w, sample_weight_val=vl_w)

    if with_extras:
        for tgt in EXTRA_TARGETS:
            if tgt not in tr.columns:
                continue
            mask_tr = ~tr[tgt].isna()
            mask_vl = ~vl[tgt].isna()
            if mask_tr.sum() < 100:
                print(f"[{tgt}] yeterli veri yok, atlandi")
                continue
            print(f"[{tgt}]")
            models[tgt] = train_one(
                tr.loc[mask_tr, feat_cols], tr.loc[mask_tr, tgt],
                vl.loc[mask_vl, feat_cols], vl.loc[mask_vl, tgt],
                tgt,
                sample_weight=tr_w[mask_tr.values],
                sample_weight_val=vl_w[mask_vl.values],
            )
    return models, feat_cols


def train_one(X_tr, y_tr, X_val, y_val, target: str,
              sample_weight=None, sample_weight_val=None) -> xgb.XGBRegressor:
    """4 ayri Poisson regressor egitir. Hyperparams: best_hp.json varsa override.
    sample_weight: time-weighting icin (eski maclar daha az agirlikli)."""
    overrides = _load_best_params()
    params = {
        "max_depth":         overrides.get("max_depth", 6),
        "learning_rate":     overrides.get("learning_rate", 0.03),
        "min_child_weight":  overrides.get("min_child_weight", 4),
        "subsample":         overrides.get("subsample", 0.85),
        "colsample_bytree":  overrides.get("colsample_bytree", 0.85),
        "reg_lambda":        overrides.get("reg_lambda", 1.0),
        "reg_alpha":         overrides.get("reg_alpha", 0.0),
    }
    model = xgb.XGBRegressor(
        objective="count:poisson",
        eval_metric="poisson-nloglik",
        tree_method="hist",
        n_estimators=1500,
        early_stopping_rounds=50,
        verbosity=0,
        **params,
    )
    fit_kwargs = {"eval_set": [(X_val, y_val)], "verbose": False}
    if sample_weight is not None:
        fit_kwargs["sample_weight"] = sample_weight
    if sample_weight_val is not None:
        fit_kwargs["sample_weight_eval_set"] = [sample_weight_val]
    model.fit(X_tr, y_tr, **fit_kwargs)
    print(f"  {target}: best_iter={model.best_iteration:>4}  val nLL={model.best_score:.4f}")
    return model


def train_meta_1x2(df: pd.DataFrame, base_models: dict, feat_cols: list[str],
                    seasons: tuple[str, ...]):
    """Base modelin lambda tahminleri + odds -> Logistic Regression 1X2 meta-model.

    class_weight='balanced' kullaniliyor — berabere tahmin oranini %1.5'ten %35'e cikartir.
    Overall accuracy ~3pp dusebilir ama tahmin dagilimi gercege cok daha yakindir.
    """
    df = df.copy()
    df["match_date"] = pd.to_datetime(df["match_date"])
    train_df = df[df["season"].isin(seasons)].reset_index(drop=True)
    X_base = train_df[feat_cols]
    preds = {t: base_models[t].predict(X_base) for t in TARGETS}

    meta_X = build_meta_features(train_df, preds)
    scaler = StandardScaler()
    meta_X_scaled = scaler.fit_transform(meta_X)
    # D x1.3: orta yol — None (D recall %1.5) ve Balanced (D over-predict) arasinda
    # Walking-forward'da overall 49.84%, D recall 24.6%, dengeli tahmin dagilimi
    meta = LogisticRegression(max_iter=2000, C=1.0,
                               class_weight={"H": 1.0, "D": 1.3, "A": 1.0})
    meta.fit(meta_X_scaled, train_df["ftr"].values)
    print(f"Meta 1X2 (D x1.3): egitim accuracy = {meta.score(meta_X_scaled, train_df['ftr'].values)*100:.2f}%")
    return meta, scaler


def main() -> int:
    if not FEATURE_PATH.exists():
        print("Feature CSV yok. Once: python -m src.features.build")
        return 1

    df = pd.read_csv(FEATURE_PATH)
    print(f"Production egitim — tum oynanmis sezonlar: {ALL_SEASONS}\n")
    models, feat_cols = train_models(df, ALL_SEASONS)

    print("\nMeta-stacking 1X2 modeli egitiliyor...")
    meta_model, meta_scaler = train_meta_1x2(df, models, feat_cols, ALL_SEASONS)

    # Toplam ozellik onemi (4 modelin ortalamasi)
    print("\n=== En onemli 10 ozellik (4 modelin ortalama gain) ===")
    importances = pd.DataFrame(
        {tgt: pd.Series(models[tgt].get_booster().get_score(importance_type="gain"))
         for tgt in TARGETS}
    ).fillna(0)
    importances["avg"] = importances.mean(axis=1)
    top = importances.sort_values("avg", ascending=False).head(10)
    for name, row in top.iterrows():
        print(f"  {name:<35} avg_gain={row['avg']:>8.2f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({
            "models": models,
            "feature_cols": feat_cols,
            "meta_1x2": meta_model,
            "meta_scaler": meta_scaler,
        }, f)
    print(f"\nKaydedildi: {MODEL_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
