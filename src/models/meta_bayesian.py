"""Bayesian-flavored meta-stacking ensemble.

3 farkli meta-classifier'in soft voting ortalamasi:
  1. LogisticRegression — mevcut baseline (gradient-based, parametric)
  2. GaussianNB — Naive Bayes (Bayesian, feature independence varsayimi)
  3. CalibratedClassifierCV + LR — kalibre olasiliklar (Bayesian-like)

Ensemble olasilik ortalamasi alir, en yuksek olasilikli sinifi secer.
"""
from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

from src.features.build import FEATURE_PATH
from src.models.meta_stacking import build_meta_features


def train_meta_ensemble(meta_X: pd.DataFrame, y: np.ndarray):
    """3 meta-classifier'i egit ve scaler ile birlikte don."""
    scaler = StandardScaler()
    X_scaled = np.ascontiguousarray(scaler.fit_transform(meta_X))
    y = np.asarray(y)

    lr = LogisticRegression(max_iter=2000, C=1.0)
    lr.fit(X_scaled, y)

    nb = GaussianNB()
    nb.fit(X_scaled, y)

    # Calibrated LR (isotonic, 5-fold) — kalibre olasiliklar
    cal = CalibratedClassifierCV(
        LogisticRegression(max_iter=2000, C=1.0),
        method="isotonic",
        cv=5,
    )
    cal.fit(X_scaled, y)

    return {"scaler": scaler, "lr": lr, "nb": nb, "cal": cal}


def predict_ensemble(meta_X: pd.DataFrame, ens: dict) -> tuple[np.ndarray, dict]:
    """3 classifier'in olasilik ortalamasini al, en olasi sinifi don.

    Donus:
        predictions: shape (n,) - tahmin edilen sinif harflerinin dizisi
        probs: dict with 'lr', 'nb', 'cal', 'ensemble' — her birinin (n, 3) olasilik matrisi
    """
    X_scaled = ens["scaler"].transform(meta_X)
    probs = {}
    for name, clf in [("lr", ens["lr"]), ("nb", ens["nb"]), ("cal", ens["cal"])]:
        p = clf.predict_proba(X_scaled)
        # sinif sirasini A/D/H'a hizala
        classes = list(clf.classes_)
        idx = [classes.index(c) for c in ["A", "D", "H"]]
        probs[name] = p[:, idx]
    probs["ensemble"] = (probs["lr"] + probs["nb"] + probs["cal"]) / 3.0
    preds = np.array(["A", "D", "H"])[probs["ensemble"].argmax(axis=1)]
    return preds, probs


def evaluate_bayesian_fold(df: pd.DataFrame, train_seasons, test_season):
    """Bir fold'da 4 yontemin (lr/nb/cal/ensemble) 1X2 dogrulugu."""
    from src.models.xgb_train import TARGETS, train_models  # lazy

    base_models, feat_cols = train_models(df, train_seasons, with_extras=False)

    train_df = df[df["season"].isin(train_seasons)].reset_index(drop=True)
    preds_train = {t: base_models[t].predict(train_df[feat_cols]) for t in TARGETS}
    meta_X_train = build_meta_features(train_df, preds_train)
    y_train = train_df["ftr"].values

    ens = train_meta_ensemble(meta_X_train, y_train)

    test = df[df["season"] == test_season].reset_index(drop=True)
    preds_test = {t: base_models[t].predict(test[feat_cols]) for t in TARGETS}
    meta_X_test = build_meta_features(test, preds_test)
    _, probs = predict_ensemble(meta_X_test, ens)
    y_test = test["ftr"].values

    results = {"test_season": test_season, "n": len(test)}
    for name in ("lr", "nb", "cal", "ensemble"):
        pred = np.array(["A", "D", "H"])[probs[name].argmax(axis=1)]
        results[f"{name}_correct"] = int((pred == y_test).sum())
        results[f"{name}_pct"] = 100 * results[f"{name}_correct"] / len(test)
    return results


def main() -> int:
    from src.evaluation.walk_forward import FOLDS  # lazy

    df = pd.read_csv(FEATURE_PATH)
    df["match_date"] = pd.to_datetime(df["match_date"])

    print("=" * 78)
    print(" BAYESIAN META-STACKING — 3-classifier ensemble (LR + NB + Calibrated)")
    print("=" * 78)

    results = []
    for test_season, train_seasons in FOLDS:
        print(f"\n--- Fold: {test_season} ---")
        r = evaluate_bayesian_fold(df, train_seasons, test_season)
        print(f"  LR:       {r['lr_pct']:>5.2f}%")
        print(f"  NB:       {r['nb_pct']:>5.2f}%")
        print(f"  Cal-LR:   {r['cal_pct']:>5.2f}%")
        print(f"  Ensemble: {r['ensemble_pct']:>5.2f}%")
        results.append(r)

    print("\n" + "=" * 78)
    print(" AGGREGATE 1X2 DOGRULUK (4 fold)")
    print("=" * 78)
    total_n = sum(r["n"] for r in results)
    for name, label in [("lr", "LogisticRegression"),
                         ("nb", "GaussianNB"),
                         ("cal", "Calibrated LR (isotonic)"),
                         ("ensemble", "Ensemble (soft voting)")]:
        correct = sum(r[f"{name}_correct"] for r in results)
        pct = 100 * correct / total_n
        marker = " ***" if name == "ensemble" else ""
        print(f"  {label:<28}: {correct:>5}/{total_n} = {pct:>5.2f}%{marker}")

    print("\nKarsilastirma (eski metricler):")
    print("  Joint argmax 1X2:    40.08%")
    print("  Expected rounded:    46.34%")
    print("  Meta LR (mevcut):    49.58%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
