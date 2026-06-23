"""Anti-Bookmaker model: bookmaker odds OFF ile eğit, sapmaları analiz et.

Soru: Bookmaker odds olmadan model ne kadar dogru tahmin yapar?
İki modelin tahminlerinin farkli oldugu maclar — value bet adayi.
"""
from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.evaluation.walk_forward import FOLDS
from src.features.build import FEATURE_PATH
from src.models.meta_stacking import build_meta_features
from src.models.xgb_train import (
    ALL_SEASONS, TARGETS, TIME_WEIGHT_XI, _load_best_params, feature_columns,
)


def feature_columns_no_odds(df: pd.DataFrame) -> list[str]:
    """Bookmaker odds OFF feature seti."""
    all_cols = feature_columns(df)
    # odds_ prefix'i ile baslayan TUM feature'lari hariç tut
    return [c for c in all_cols if not c.startswith("odds_")]


def train_anti_bookmaker(df, seasons):
    """4-target Poisson model — bookmaker odds OLMADAN."""
    df = df.copy()
    df["match_date"] = pd.to_datetime(df["match_date"])
    df["h1_h"] = df["hthg"]; df["h1_a"] = df["htag"]
    df["h2_h"] = df["fthg"] - df["hthg"]; df["h2_a"] = df["ftag"] - df["htag"]

    train = df[df["season"].isin(seasons)].sort_values("match_date").reset_index(drop=True)
    cutoff = int(0.9 * len(train))
    tr = train.iloc[:cutoff]; vl = train.iloc[cutoff:]

    ref_date = train["match_date"].max()
    tr_w = np.exp(-TIME_WEIGHT_XI * (ref_date - tr["match_date"]).dt.days.values)
    vl_w = np.exp(-TIME_WEIGHT_XI * (ref_date - vl["match_date"]).dt.days.values)

    feat_cols = feature_columns_no_odds(df)
    print(f"  Anti-bookmaker feature sayisi: {len(feat_cols)} (mevcut model: {len(feature_columns(df))})")

    overrides = _load_best_params()
    params = {
        "max_depth": overrides.get("max_depth", 6),
        "learning_rate": overrides.get("learning_rate", 0.03),
        "min_child_weight": overrides.get("min_child_weight", 4),
        "subsample": overrides.get("subsample", 0.85),
        "colsample_bytree": overrides.get("colsample_bytree", 0.85),
        "reg_lambda": overrides.get("reg_lambda", 1.0),
        "reg_alpha": overrides.get("reg_alpha", 0.0),
    }

    models = {}
    for tgt in TARGETS:
        m = xgb.XGBRegressor(
            objective="count:poisson", eval_metric="poisson-nloglik", tree_method="hist",
            n_estimators=1500, early_stopping_rounds=50, verbosity=0, **params,
        )
        m.fit(tr[feat_cols], tr[tgt], eval_set=[(vl[feat_cols], vl[tgt])],
              sample_weight=tr_w, sample_weight_eval_set=[vl_w], verbose=False)
        models[tgt] = m
    return models, feat_cols


def evaluate_anti_fold(df, train_seasons, test_season):
    """Anti-bookmaker meta-stacked 1X2 + skor."""
    models, feat_cols = train_anti_bookmaker(df, train_seasons)

    # Meta LR egitimi (anti-bookmaker meta)
    train_df = df[df["season"].isin(train_seasons)].reset_index(drop=True)
    preds_train = {t: models[t].predict(train_df[feat_cols]) for t in TARGETS}
    # build_meta_features bookmaker odds kullanır — alternatif: sadece lambdas + ratings
    # En basit: build_meta_features cagir ama odds NaN'a cevir? Yok, sadece lambdas + ratings ile meta
    meta_X_train = pd.DataFrame({
        "lam_home": preds_train["h1_h"] + preds_train["h2_h"],
        "lam_away": preds_train["h1_a"] + preds_train["h2_a"],
        "lam_diff": (preds_train["h1_h"] + preds_train["h2_h"])
                    - (preds_train["h1_a"] + preds_train["h2_a"]),
        "elo_diff": train_df["elo_diff"].fillna(0).values,
        "berrar_exp_diff": train_df.get("berrar_exp_diff", pd.Series(0)).fillna(0).values,
        "position_diff": train_df.get("position_diff", pd.Series(0)).fillna(0).values,
    }).fillna(0)

    scaler = StandardScaler()
    X_scaled = np.ascontiguousarray(scaler.fit_transform(meta_X_train))
    meta = LogisticRegression(max_iter=2000, C=1.0,
                               class_weight={"H": 1.0, "D": 1.3, "A": 1.0})
    meta.fit(X_scaled, train_df["ftr"].values)

    # Test
    test = df[df["season"] == test_season].reset_index(drop=True)
    preds_test = {t: models[t].predict(test[feat_cols]) for t in TARGETS}
    meta_X_test = pd.DataFrame({
        "lam_home": preds_test["h1_h"] + preds_test["h2_h"],
        "lam_away": preds_test["h1_a"] + preds_test["h2_a"],
        "lam_diff": (preds_test["h1_h"] + preds_test["h2_h"])
                    - (preds_test["h1_a"] + preds_test["h2_a"]),
        "elo_diff": test["elo_diff"].fillna(0).values,
        "berrar_exp_diff": test.get("berrar_exp_diff", pd.Series(0)).fillna(0).values,
        "position_diff": test.get("position_diff", pd.Series(0)).fillna(0).values,
    }).fillna(0)
    X_test_scaled = scaler.transform(meta_X_test)
    pred_1x2 = meta.predict(X_test_scaled)

    return test["ftr"].values, pred_1x2


def main():
    df = pd.read_csv(FEATURE_PATH)
    df["match_date"] = pd.to_datetime(df["match_date"])

    print("=" * 70)
    print(" ANTI-BOOKMAKER MODEL — bookmaker odds OFF, sadece istatistik")
    print("=" * 70)

    all_actual, all_pred = [], []
    for test_season, train_seasons in FOLDS:
        print(f"\n--- Fold: {test_season} ---")
        actual, pred = evaluate_anti_fold(df, train_seasons, test_season)
        all_actual.extend(actual)
        all_pred.extend(pred)
        n = len(actual)
        correct = (actual == pred).sum()
        print(f"  Accuracy: {correct}/{n} = {100*correct/n:.2f}%")

    actual = np.array(all_actual)
    pred = np.array(all_pred)
    n = len(actual)
    correct = (actual == pred).sum()

    print(f"\n=== AGGREGATE: {correct}/{n} = {100*correct/n:.2f}% ===")
    print(f"\nKarsilastirma:")
    print(f"  Mevcut NN+Meta (D x1.3):    ~49.84% (bookmaker dahil)")
    print(f"  Anti-bookmaker:             {100*correct/n:.2f}% (sadece istatistik)")
    print(f"  Fark: {(100*correct/n) - 49.84:+.2f}pp")

    print(f"\nTahmin dagilimi (anti-bookmaker):")
    for c in ["H", "D", "A"]:
        cnt = (pred == c).sum()
        actual_cnt = (actual == c).sum()
        print(f"  {c}: tahmin {cnt} ({100*cnt/n:.1f}%) | gercek {actual_cnt} ({100*actual_cnt/n:.1f}%)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
