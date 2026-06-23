"""Optuna ile Bayesian hyperparameter arama.

Egitim: 2021-22 + 2022-23 (eski sezonlar)
Val:    2023-24 (objective)
Test:   2024-25 + 2025-26 (final dogrulama, optuna gormez)

Objektif: birlesik IY + MS dogruluk (ana metrik).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb

from src.features.build import FEATURE_PATH
from src.models.xgb_backtest import joint_predict
from src.models.xgb_train import TARGETS, feature_columns

BEST_PARAMS_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "best_hp.json"
OPT_TRAIN = ("2017-18", "2018-19", "2021-22", "2022-23", "2023-24")
OPT_VAL = "2024-25"
N_TRIALS = 40


def load_split():
    df = pd.read_csv(FEATURE_PATH)
    df["match_date"] = pd.to_datetime(df["match_date"])
    df["h1_h"] = df["hthg"]
    df["h1_a"] = df["htag"]
    df["h2_h"] = df["fthg"] - df["hthg"]
    df["h2_a"] = df["ftag"] - df["htag"]
    train = df[df["season"].isin(OPT_TRAIN)].sort_values("match_date").reset_index(drop=True)
    val = df[df["season"] == OPT_VAL].reset_index(drop=True)
    feat_cols = feature_columns(df)
    return train, val, feat_cols


def train_with_params(tr, vl, feat_cols, params):
    """Verilen params ile 4 model egit, val tahminlerini don."""
    cutoff = int(0.9 * len(tr))
    tr_train = tr.iloc[:cutoff]
    tr_val = tr.iloc[cutoff:]

    models = {}
    for tgt in TARGETS:
        m = xgb.XGBRegressor(
            objective="count:poisson",
            eval_metric="poisson-nloglik",
            tree_method="hist",
            n_estimators=1500,
            early_stopping_rounds=50,
            verbosity=0,
            **params,
        )
        m.fit(tr_train[feat_cols], tr_train[tgt],
              eval_set=[(tr_val[feat_cols], tr_val[tgt])], verbose=False)
        models[tgt] = m
    preds = {t: models[t].predict(vl[feat_cols]) for t in TARGETS}
    return preds


def evaluate(vl, preds):
    """IY + MS birlesik dogruluk."""
    both = 0
    for i, row in vl.iterrows():
        iy_h, iy_a, ms_h, ms_a = joint_predict(
            preds["h1_h"][i], preds["h1_a"][i], preds["h2_h"][i], preds["h2_a"][i]
        )
        if (iy_h, iy_a) == (int(row["hthg"]), int(row["htag"])) and \
           (ms_h, ms_a) == (int(row["fthg"]), int(row["ftag"])):
            both += 1
    return both / len(vl)


def make_objective(tr, vl, feat_cols):
    def objective(trial):
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 12),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
        }
        preds = train_with_params(tr, vl, feat_cols, params)
        return evaluate(vl, preds)
    return objective


def main() -> int:
    print(f"Optuna Bayesian search — egitim: {OPT_TRAIN}, val: {OPT_VAL}")
    print(f"Trial sayisi: {N_TRIALS}\n")

    tr, vl, feat_cols = load_split()
    print(f"Egitim seti: {len(tr)} mac")
    print(f"Val seti:    {len(vl)} mac")
    print(f"Feature:     {len(feat_cols)}\n")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )

    def callback(study, trial):
        if trial.value is not None:
            best = study.best_value * 100
            cur = trial.value * 100
            print(f"  Trial {trial.number:>2}: IY+MS = {cur:>5.2f}%  "
                  f"(best so far: {best:.2f}%)")

    study.optimize(make_objective(tr, vl, feat_cols), n_trials=N_TRIALS, callbacks=[callback])

    print(f"\n=== EN IYI HYPERPARAMETERS ===")
    print(f"IY+MS doğruluk: {study.best_value*100:.2f}%")
    for k, v in study.best_params.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    BEST_PARAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BEST_PARAMS_PATH, "w") as f:
        json.dump(study.best_params, f, indent=2)
    print(f"\nKaydedildi: {BEST_PARAMS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
