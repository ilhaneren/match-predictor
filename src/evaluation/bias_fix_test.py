"""Class-weighted LR ile berabere bias'ini duzelt."""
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


def evaluate_balanced_fold(df, train_seasons, test_season, class_weight):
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


def report(actual, pred, label):
    n = len(actual)
    print(f"\n=== {label} (n={n}) ===")
    print(f"  Tahmin dagilimi:")
    for c in ["H", "D", "A"]:
        cnt = (pred == c).sum()
        print(f"    {c}: {cnt} ({100*cnt/n:.1f}%)")
    overall_acc = 100 * (actual == pred).sum() / n
    print(f"  Overall accuracy: {overall_acc:.2f}%")
    for c in ["H", "D", "A"]:
        tp = ((actual == c) & (pred == c)).sum()
        fn = ((actual == c) & (pred != c)).sum()
        recall = 100 * tp / (tp + fn) if (tp + fn) > 0 else 0
        print(f"    {c} recall: {recall:.1f}%")


def main():
    df = pd.read_csv(FEATURE_PATH)
    df["match_date"] = pd.to_datetime(df["match_date"])

    print("=" * 70)
    print(" CLASS_WEIGHT KARSILASTIRMA — None vs 'balanced' vs custom")
    print("=" * 70)

    # 3 weight stratejisi test
    strategies = {
        "Mevcut (no weight)": None,
        "Balanced (sklearn auto)": "balanced",
        # Custom: berabereye ekstra boost
        "Custom (D x1.5)": {"H": 1.0, "D": 1.5, "A": 1.0},
    }

    results = {}
    for label, cw in strategies.items():
        print(f"\n>>> Strateji: {label}")
        all_a, all_p = [], []
        for test_season, train_seasons in FOLDS:
            print(f"  Fold {test_season}...")
            actual, pred = evaluate_balanced_fold(df, train_seasons, test_season, cw)
            all_a.extend(actual)
            all_p.extend(pred)
        actual = np.array(all_a)
        pred = np.array(all_p)
        results[label] = (actual, pred)

    for label, (actual, pred) in results.items():
        report(actual, pred, label)

    return 0


if __name__ == "__main__":
    sys.exit(main())
