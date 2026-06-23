"""Multi-target stacking: meta-classifier direkt MS skor tahmin eder.

Yaklasim (Berrar 2023 Challenge winner mantigi):
  - Eğitim setindeki en sik 20 skoru "sinif" yap
  - Diger nadir skorlar "other" kategorisi
  - Meta-features (lambdas + odds + ratings) -> XGBoost multi-class classifier
  - Tahmin: en yuksek olasilikli sinif

Karsilastirma hedefi:
  - Joint argmax MS exact:    9.27%
  - Expected rounded MS exact: 12.18%
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.features.build import FEATURE_PATH
from src.models.meta_stacking import build_meta_features

TOP_N_SCORES = 20


def top_n_scores(train_df: pd.DataFrame, n: int = TOP_N_SCORES) -> set:
    """Train setinde en sik gorulen N skoru bul."""
    counts = train_df.groupby(["fthg", "ftag"]).size().sort_values(ascending=False)
    return set(counts.head(n).index.tolist())


def score_to_label(h: int, a: int, top_set: set) -> str:
    return f"{h}-{a}" if (h, a) in top_set else "other"


def train_meta_score(meta_X: pd.DataFrame, scores: list, top_set: set) -> dict:
    labels = np.array([score_to_label(int(h), int(a), top_set) for h, a in scores])
    le = LabelEncoder()
    y = le.fit_transform(labels)
    scaler = StandardScaler()
    X = np.ascontiguousarray(scaler.fit_transform(meta_X))
    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=len(le.classes_),
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        min_child_weight=5,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        tree_method="hist",
        verbosity=0,
    )
    model.fit(X, y)
    return {"model": model, "scaler": scaler, "le": le, "top_set": top_set}


def predict_meta_score(meta_X: pd.DataFrame, bundle: dict) -> np.ndarray:
    X = bundle["scaler"].transform(meta_X)
    pred_idx = bundle["model"].predict(X)
    return bundle["le"].inverse_transform(pred_idx)


def evaluate_score_meta_fold(df: pd.DataFrame, train_seasons, test_season) -> dict:
    from src.models.xgb_train import TARGETS, train_models  # lazy

    base_models, feat_cols = train_models(df, train_seasons, with_extras=False)

    train_df = df[df["season"].isin(train_seasons)].reset_index(drop=True)
    top_set = top_n_scores(train_df)
    print(f"  Top-{TOP_N_SCORES} skor: {sorted(top_set, key=lambda x: (-train_df.groupby(['fthg','ftag']).size().get(x, 0)))[:8]} ...")

    preds_train = {t: base_models[t].predict(train_df[feat_cols]) for t in TARGETS}
    meta_X_train = build_meta_features(train_df, preds_train)
    scores_train = list(zip(train_df["fthg"], train_df["ftag"]))
    bundle = train_meta_score(meta_X_train, scores_train, top_set)

    test = df[df["season"] == test_season].reset_index(drop=True)
    preds_test = {t: base_models[t].predict(test[feat_cols]) for t in TARGETS}
    meta_X_test = build_meta_features(test, preds_test)
    pred_labels = predict_meta_score(meta_X_test, bundle)

    correct = 0
    other_count = 0
    for pred, fthg, ftag in zip(pred_labels, test["fthg"].values, test["ftag"].values):
        if pred == "other":
            other_count += 1
            continue
        h, a = map(int, pred.split("-"))
        if (h, a) == (int(fthg), int(ftag)):
            correct += 1

    # Pred dagilim
    unique_preds = len(set(pred_labels))

    return {
        "test_season": test_season,
        "n": len(test),
        "correct": correct,
        "pct": 100 * correct / len(test),
        "other_count": other_count,
        "unique_preds": unique_preds,
    }


def main() -> int:
    from src.evaluation.walk_forward import FOLDS  # lazy

    df = pd.read_csv(FEATURE_PATH)
    df["match_date"] = pd.to_datetime(df["match_date"])

    print("=" * 70)
    print(" MULTI-TARGET STACKING — Direct MS skor classifier")
    print(f" (top {TOP_N_SCORES} en sik skor + 'other' kategorisi)")
    print("=" * 70)

    results = []
    for test_season, train_seasons in FOLDS:
        print(f"\n--- Fold: {test_season} ---")
        r = evaluate_score_meta_fold(df, train_seasons, test_season)
        print(f"  MS skor exact: {r['correct']}/{r['n']} = {r['pct']:.2f}%  "
              f"(other: {r['other_count']}, unique pred: {r['unique_preds']})")
        results.append(r)

    total_n = sum(r["n"] for r in results)
    total = sum(r["correct"] for r in results)
    other_total = sum(r["other_count"] for r in results)

    print("\n" + "=" * 70)
    print(f" AGGREGATE: {total}/{total_n} = {100 * total / total_n:.2f}%")
    print(f" 'other' tahmin sayisi: {other_total}/{total_n} = {100 * other_total / total_n:.1f}%")
    print("=" * 70)

    print("\nKarsilastirma (MS skor exact):")
    print("  Joint argmax:         9.27%")
    print("  Expected rounded:     12.18%  (mevcut en iyi)")
    print(f"  Multi-target meta:    {100 * total / total_n:.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
