"""NN lambdas -> LR meta-stacking 1X2 — XGB meta (%49.58) ile karsilastirma."""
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
from src.models.xgb_train import TARGETS


def evaluate_nn_meta_fold(df, train_seasons, test_season):
    bundle = train_torch_models(df, train_seasons, with_extras=False)

    # Meta egitim
    train_df = df[df["season"].isin(train_seasons)].reset_index(drop=True)
    nn_train_preds = predict_torch(bundle, train_df)
    meta_X_train = build_meta_features(train_df, nn_train_preds)
    scaler = StandardScaler()
    X_train_scaled = np.ascontiguousarray(scaler.fit_transform(meta_X_train))
    meta = LogisticRegression(max_iter=2000, C=1.0)
    meta.fit(X_train_scaled, train_df["ftr"].values)

    # Test
    test = df[df["season"] == test_season].reset_index(drop=True)
    nn_test_preds = predict_torch(bundle, test)
    meta_X_test = build_meta_features(test, nn_test_preds)
    X_test_scaled = scaler.transform(meta_X_test)
    pred = meta.predict(X_test_scaled)
    correct = int((pred == test["ftr"].values).sum())
    return {"test_season": test_season, "n": len(test),
            "correct": correct, "pct": 100 * correct / len(test)}


def main():
    df = pd.read_csv(FEATURE_PATH)
    df["match_date"] = pd.to_datetime(df["match_date"])

    print("=" * 70)
    print(" NN LAMBDAS -> LR META 1X2 WALKING-FORWARD")
    print("=" * 70)

    results = []
    for test_season, train_seasons in FOLDS:
        print(f"\n--- Fold: {test_season} ---")
        r = evaluate_nn_meta_fold(df, train_seasons, test_season)
        print(f"  NN meta 1X2: {r['pct']:.2f}%")
        results.append(r)

    total_n = sum(r["n"] for r in results)
    total = sum(r["correct"] for r in results)
    print(f"\n=== AGGREGATE NN+META 1X2: {total}/{total_n} = {100*total/total_n:.2f}% ===")
    print("\nKarsilastirma:")
    print("  XGB + Meta LR (mevcut prod): 49.58%")
    print("  NN argmax (no meta):         41.06%")
    print(f"  NN + Meta LR:                {100*total/total_n:.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
