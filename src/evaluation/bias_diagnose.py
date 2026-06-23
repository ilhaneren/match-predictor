"""Deplasman bias diagnose: Gercek 1X2 vs Tahmin 1X2 dagilimi.

Walking-forward'da NN meta 1X2 ve XGB meta 1X2 tahminleri 1X2 outcome'larina
gore hangi yonde sapma var?
"""
from __future__ import annotations

import pickle
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

from src.evaluation.walk_forward import FOLDS
from src.features.build import FEATURE_PATH
from src.models.meta_stacking import build_meta_features
from src.models.nn_torch import predict_torch, train_torch_models
from src.models.xgb_train import TARGETS, train_models


def diagnose_fold(df, train_seasons, test_season):
    """Fold'da gercek vs NN meta + XGB meta tahmin sayilari."""
    xgb_models, feat_cols = train_models(df, train_seasons, with_extras=False)
    nn_bundle = train_torch_models(df, train_seasons, with_extras=False)

    # Meta egitim
    train_df = df[df["season"].isin(train_seasons)].reset_index(drop=True)
    nn_train_preds = predict_torch(nn_bundle, train_df)
    meta_X_train = build_meta_features(train_df, nn_train_preds)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_scaled = np.ascontiguousarray(scaler.fit_transform(meta_X_train))
    meta = LogisticRegression(max_iter=2000, C=1.0)
    meta.fit(X_scaled, train_df["ftr"].values)

    # Test
    test = df[df["season"] == test_season].reset_index(drop=True)
    nn_test_preds = predict_torch(nn_bundle, test)
    meta_X_test = build_meta_features(test, nn_test_preds)
    X_test_scaled = scaler.transform(meta_X_test)
    nn_pred = meta.predict(X_test_scaled)

    return test["ftr"].values, nn_pred


def main():
    df = pd.read_csv(FEATURE_PATH)
    df["match_date"] = pd.to_datetime(df["match_date"])

    print("=" * 70)
    print(" DEPLASMAN BIAS DIAGNOSE — NN Meta 1X2 dagilimi")
    print("=" * 70)

    all_actual, all_pred = [], []
    for test_season, train_seasons in FOLDS:
        print(f"\n--- Fold: {test_season} ---")
        actual, pred = diagnose_fold(df, train_seasons, test_season)
        all_actual.extend(actual)
        all_pred.extend(pred)

    actual = np.array(all_actual)
    pred = np.array(all_pred)
    n = len(actual)

    print(f"\n\n=== TOPLAM ({n} mac) ===")
    print(f"  Gercek dagilim:")
    for c in ["H", "D", "A"]:
        cnt = (actual == c).sum()
        print(f"    {c}: {cnt:>5} ({100*cnt/n:.1f}%)")
    print(f"  Tahmin dagilim (NN Meta argmax):")
    for c in ["H", "D", "A"]:
        cnt = (pred == c).sum()
        print(f"    {c}: {cnt:>5} ({100*cnt/n:.1f}%)")

    print(f"\n=== CONFUSION MATRIX (gercek vs tahmin) ===")
    print(f"  {'':>10} {'pred_H':>8} {'pred_D':>8} {'pred_A':>8}")
    for actual_c in ["H", "D", "A"]:
        row = f"  act_{actual_c}: "
        for pred_c in ["H", "D", "A"]:
            cnt = ((actual == actual_c) & (pred == pred_c)).sum()
            row += f"{cnt:>8}"
        print(row)

    print(f"\n=== HER OUTCOME ICIN RECALL & PRECISION ===")
    for c in ["H", "D", "A"]:
        tp = ((actual == c) & (pred == c)).sum()
        fn = ((actual == c) & (pred != c)).sum()
        fp = ((actual != c) & (pred == c)).sum()
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        print(f"  {c}: recall={recall*100:.1f}% (gercekten {c}'i bilme orani), "
              f"precision={precision*100:.1f}% (tahmin {c}'in dogru olma orani)")

    print(f"\n=== YORUM ===")
    actual_a = (actual == "A").sum()
    pred_a = (pred == "A").sum()
    diff = (actual_a - pred_a) / actual_a * 100
    if diff > 5:
        print(f"  Deplasman ZAYIF tahmin ediliyor: {diff:.0f}% eksik")
    elif diff < -5:
        print(f"  Deplasman FAZLA tahmin ediliyor: {-diff:.0f}% fazla")
    else:
        print(f"  Deplasman tahmin sayisi dengeli ({diff:+.0f}%)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
