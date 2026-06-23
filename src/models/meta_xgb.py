"""XGBoost meta-classifier — LR yerine gradient boosting.

Aynı meta-stacking yapisi (XGBoost lambdas + odds + ratings -> 1X2),
sadece son katman XGBClassifier.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.features.build import FEATURE_PATH
from src.models.meta_stacking import build_meta_features


def train_meta_xgb(meta_X: pd.DataFrame, y: np.ndarray) -> dict:
    """XGBoost multi-class classifier — H/D/A."""
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    scaler = StandardScaler()
    X_scaled = np.ascontiguousarray(scaler.fit_transform(meta_X))

    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        min_child_weight=5,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        tree_method="hist",
        verbosity=0,
    )
    model.fit(X_scaled, y_encoded)
    return {"model": model, "scaler": scaler, "le": le}


def predict_meta_xgb(meta_X: pd.DataFrame, bundle: dict) -> np.ndarray:
    """Probs in A/D/H order."""
    X_scaled = bundle["scaler"].transform(meta_X)
    probs_raw = bundle["model"].predict_proba(X_scaled)
    classes = list(bundle["le"].classes_)
    idx = [classes.index(c) for c in ["A", "D", "H"]]
    return probs_raw[:, idx]


def evaluate_xgb_meta_fold(df: pd.DataFrame, train_seasons, test_season) -> dict:
    from src.models.xgb_train import TARGETS, train_models  # lazy

    base_models, feat_cols = train_models(df, train_seasons, with_extras=False)

    train_df = df[df["season"].isin(train_seasons)].reset_index(drop=True)
    preds_train = {t: base_models[t].predict(train_df[feat_cols]) for t in TARGETS}
    meta_X_train = build_meta_features(train_df, preds_train)
    bundle = train_meta_xgb(meta_X_train, train_df["ftr"].values)

    test = df[df["season"] == test_season].reset_index(drop=True)
    preds_test = {t: base_models[t].predict(test[feat_cols]) for t in TARGETS}
    meta_X_test = build_meta_features(test, preds_test)
    probs = predict_meta_xgb(meta_X_test, bundle)
    preds = np.array(["A", "D", "H"])[probs.argmax(axis=1)]

    correct = int((preds == test["ftr"].values).sum())
    return {
        "test_season": test_season,
        "n": len(test),
        "correct": correct,
        "pct": 100 * correct / len(test),
    }


def main() -> int:
    from src.evaluation.walk_forward import FOLDS  # lazy

    df = pd.read_csv(FEATURE_PATH)
    df["match_date"] = pd.to_datetime(df["match_date"])

    print("=" * 70)
    print(" XGBoost META-CLASSIFIER (LR yerine gradient boosting)")
    print("=" * 70)

    results = []
    for test_season, train_seasons in FOLDS:
        print(f"\n--- Fold: {test_season} ---")
        r = evaluate_xgb_meta_fold(df, train_seasons, test_season)
        print(f"  XGBoost meta 1X2: {r['pct']:.2f}%  ({r['correct']}/{r['n']})")
        results.append(r)

    total_n = sum(r["n"] for r in results)
    total = sum(r["correct"] for r in results)
    print("\n" + "=" * 70)
    print(f" AGGREGATE: {total}/{total_n} = {100 * total / total_n:.2f}%")
    print("=" * 70)
    print("\nKarsilastirma:")
    print("  Joint argmax:        40.08%")
    print("  Expected rounded:    46.34%")
    print("  Meta LR (mevcut):    49.58%")
    print(f"  Meta XGBoost:        {100 * total / total_n:.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
