"""Class weight ince ayar — D ne kadar boost edilmeli?

Test:
  - weight=None (eski): D recall 1.5%, overall 51.66%
  - weight='balanced': D recall 35.5%, overall 48.48% (asiri D)
  - Hafif boost (D: 1.3-2.0): orta yol — D recall ~15-25%, overall ~50%?
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.evaluation.walk_forward import FOLDS
from src.features.build import FEATURE_PATH
from src.models.meta_stacking import build_meta_features
from src.models.nn_torch import predict_torch, train_torch_models


def evaluate_weight(df, train_seasons, test_season, class_weight):
    nn_bundle = train_torch_models(df, train_seasons, with_extras=False)
    train_df = df[df["season"].isin(train_seasons)].reset_index(drop=True)
    nn_train_preds = predict_torch(nn_bundle, train_df)
    meta_X_train = build_meta_features(train_df, nn_train_preds)
    scaler = StandardScaler()
    X_scaled = np.ascontiguousarray(scaler.fit_transform(meta_X_train))
    meta = LogisticRegression(max_iter=2000, C=1.0, class_weight=class_weight)
    meta.fit(X_scaled, train_df["ftr"].values)

    test = df[df["season"] == test_season].reset_index(drop=True)
    nn_test_preds = predict_torch(nn_bundle, test)
    meta_X_test = build_meta_features(test, nn_test_preds)
    X_test_scaled = scaler.transform(meta_X_test)
    pred = meta.predict(X_test_scaled)
    return test["ftr"].values, pred


def main():
    df = pd.read_csv(FEATURE_PATH)
    df["match_date"] = pd.to_datetime(df["match_date"])

    print("=" * 80)
    print(" CLASS WEIGHT FINE-TUNING — 6 farkli strateji walking-forward")
    print("=" * 80)

    strategies = {
        "None (eski)":              None,
        "Balanced (mevcut)":        "balanced",
        "D x1.3":                   {"H": 1.0, "D": 1.3, "A": 1.0},
        "D x1.5":                   {"H": 1.0, "D": 1.5, "A": 1.0},
        "D x1.7":                   {"H": 1.0, "D": 1.7, "A": 1.0},
        "D x2.0":                   {"H": 1.0, "D": 2.0, "A": 1.0},
    }

    print(f"\n{'Strateji':<22} {'Overall%':>9} {'H pred':>7} {'D pred':>7} {'A pred':>7} "
          f"{'H rec':>7} {'D rec':>7} {'A rec':>7}")
    print("-" * 80)

    results = {}
    for label, cw in strategies.items():
        all_a, all_p = [], []
        for test_season, train_seasons in FOLDS:
            actual, pred = evaluate_weight(df, train_seasons, test_season, cw)
            all_a.extend(actual)
            all_p.extend(pred)
        actual = np.array(all_a)
        pred = np.array(all_p)
        n = len(actual)
        overall = 100 * (actual == pred).sum() / n
        h_p = 100 * (pred == "H").sum() / n
        d_p = 100 * (pred == "D").sum() / n
        a_p = 100 * (pred == "A").sum() / n
        h_r = 100 * ((actual == "H") & (pred == "H")).sum() / max((actual == "H").sum(), 1)
        d_r = 100 * ((actual == "D") & (pred == "D")).sum() / max((actual == "D").sum(), 1)
        a_r = 100 * ((actual == "A") & (pred == "A")).sum() / max((actual == "A").sum(), 1)
        print(f"{label:<22} {overall:>8.2f}% {h_p:>6.1f}% {d_p:>6.1f}% {a_p:>6.1f}% "
              f"{h_r:>6.1f}% {d_r:>6.1f}% {a_r:>6.1f}%")
        results[label] = {"overall": overall, "h_p": h_p, "d_p": d_p, "a_p": a_p,
                          "h_r": h_r, "d_r": d_r, "a_r": a_r}

    print("\nGercek dagilim: H ~43.8%, D ~26.2%, A ~30.0%")
    print("\nIdeal: D recall yuksek + overall yuksek + dagilim gercege yakin")
    return 0


if __name__ == "__main__":
    sys.exit(main())
