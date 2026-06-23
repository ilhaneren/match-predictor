"""LightGBM ile ayni 4 Poisson regresyonu — XGBoost ensemble icin paralel.

LightGBM'in XGBoost'a gore farkli buyume stratejisi var (leaf-wise vs level-wise)
ve farkli regularization. Iki model'in ortalamasi (lambda ortalamasi) genelde
+0.3-0.5pp accuracy verir (literature standardi).
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features.build import FEATURE_PATH
from src.models.xgb_train import (
    ALL_SEASONS, EXTRA_TARGETS, TARGETS, TIME_WEIGHT_XI, feature_columns,
)

MODEL_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "lgb_models.pkl"


def train_one_lgb(X_tr, y_tr, X_val, y_val, target: str,
                   sample_weight=None, sample_weight_val=None) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(
        objective="poisson",
        n_estimators=2000,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        verbosity=-1,
    )
    callbacks = [lgb.early_stopping(50, verbose=False)]
    fit_kwargs = {"eval_set": [(X_val, y_val)], "callbacks": callbacks}
    if sample_weight is not None:
        fit_kwargs["sample_weight"] = sample_weight
    if sample_weight_val is not None:
        fit_kwargs["eval_sample_weight"] = [sample_weight_val]
    model.fit(X_tr, y_tr, **fit_kwargs)
    print(f"  {target}: best_iter={model.best_iteration_:>4}")
    return model


def train_lgb_models(df: pd.DataFrame, seasons: tuple[str, ...],
                      with_extras: bool = True) -> tuple[dict, list[str]]:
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

    ref_date = train["match_date"].max()
    tr_w = np.exp(-TIME_WEIGHT_XI * (ref_date - tr["match_date"]).dt.days.values)
    vl_w = np.exp(-TIME_WEIGHT_XI * (ref_date - vl["match_date"]).dt.days.values)

    feat_cols = feature_columns(df)
    print(f"LightGBM egitim: {len(tr)} mac, val: {len(vl)} mac, feature: {len(feat_cols)}")

    models = {}
    for tgt in TARGETS:
        print(f"[{tgt}]")
        models[tgt] = train_one_lgb(tr[feat_cols], tr[tgt], vl[feat_cols], vl[tgt], tgt,
                                     sample_weight=tr_w, sample_weight_val=vl_w)

    if with_extras:
        for tgt in EXTRA_TARGETS:
            if tgt not in tr.columns:
                continue
            mask_tr = ~tr[tgt].isna()
            mask_vl = ~vl[tgt].isna()
            if mask_tr.sum() < 100:
                continue
            print(f"[{tgt}]")
            models[tgt] = train_one_lgb(
                tr.loc[mask_tr, feat_cols], tr.loc[mask_tr, tgt],
                vl.loc[mask_vl, feat_cols], vl.loc[mask_vl, tgt],
                tgt,
                sample_weight=tr_w[mask_tr.values],
                sample_weight_val=vl_w[mask_vl.values],
            )
    return models, feat_cols


def main() -> int:
    df = pd.read_csv(FEATURE_PATH)
    print(f"LightGBM production egitim — sezonlar: {ALL_SEASONS}\n")
    models, feat_cols = train_lgb_models(df, ALL_SEASONS)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"models": models, "feature_cols": feat_cols}, f)
    print(f"\nKaydedildi: {MODEL_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
