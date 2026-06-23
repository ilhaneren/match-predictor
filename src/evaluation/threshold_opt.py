"""Optimal cutoff/threshold optimization.

XGBoost lambda tahminleri offset'ten bagimsiz. Bir kez eğit, lambda'lari sakla,
sonra cesitli offset'ler test et — hizli (~1 dakika).

Mevcut: Expected rounded -> int(round(lambda)) (default 0.5 cutoff).
Soru: 0.5 yerine 0.45 veya 0.55 daha iyi mi?
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src.evaluation.walk_forward import FOLDS
from src.features.build import FEATURE_PATH
from src.models.xgb_train import TARGETS, train_models


def compute_all_lambdas(df):
    """Tum fold'lar icin lambda tahminlerini bir kez hesapla."""
    fold_data = []
    for test_season, train_seasons in FOLDS:
        print(f"  Fold {test_season} icin XGBoost egitiliyor...")
        xgb_models, feat_cols = train_models(df, train_seasons, with_extras=False)
        test = df[df["season"] == test_season].reset_index(drop=True)
        X = test[feat_cols]
        preds = {t: xgb_models[t].predict(X) for t in TARGETS}
        fold_data.append({
            "test": test,
            "preds": preds,
        })
    return fold_data


def evaluate_offset(fold_data, offset_h, offset_a):
    """Tum fold'lar uzerinde aggregate accuracy (hizli)."""
    total = {"n": 0, "ms": 0, "iy": 0, "both": 0}
    for fd in fold_data:
        test = fd["test"]
        preds = fd["preds"]
        h1h = preds["h1_h"]; h1a = preds["h1_a"]
        h2h = preds["h2_h"]; h2a = preds["h2_a"]
        iy_h_pred = np.maximum(h1h + offset_h, 0).astype(int)
        iy_a_pred = np.maximum(h1a + offset_a, 0).astype(int)
        h2_h_pred = np.maximum(h2h + offset_h, 0).astype(int)
        h2_a_pred = np.maximum(h2a + offset_a, 0).astype(int)
        ms_h_pred = iy_h_pred + h2_h_pred
        ms_a_pred = iy_a_pred + h2_a_pred

        act_iy_h = test["hthg"].astype(int).values
        act_iy_a = test["htag"].astype(int).values
        act_ms_h = test["fthg"].astype(int).values
        act_ms_a = test["ftag"].astype(int).values

        iy_ok = (iy_h_pred == act_iy_h) & (iy_a_pred == act_iy_a)
        ms_ok = (ms_h_pred == act_ms_h) & (ms_a_pred == act_ms_a)
        both_ok = iy_ok & ms_ok

        total["n"] += len(test)
        total["ms"] += int(ms_ok.sum())
        total["iy"] += int(iy_ok.sum())
        total["both"] += int(both_ok.sum())
    return total


def main():
    df = pd.read_csv(FEATURE_PATH)
    df["match_date"] = pd.to_datetime(df["match_date"])

    print("Lambda tahminleri hesaplaniyor (4 fold)...")
    fold_data = compute_all_lambdas(df)
    print("Lambda'lar hazir. Offset taramasi:\n")

    print(f"  {'off_h':>6} {'off_a':>6} {'MS %':>7} {'IY %':>7} {'Both %':>7}")
    print("  " + "-" * 45)

    # Sembrik tarama
    best_both = -1
    best_combo = (0.5, 0.5)
    all_results = []
    for off in np.arange(0.30, 0.81, 0.025):
        r = evaluate_offset(fold_data, off, off)
        ms = 100 * r["ms"] / r["n"]
        iy = 100 * r["iy"] / r["n"]
        both = 100 * r["both"] / r["n"]
        all_results.append((off, off, ms, iy, both))
        marker = ""
        if both > best_both:
            best_both = both
            best_combo = (off, off)
            marker = "  <- best"
        print(f"  {off:>6.3f} {off:>6.3f} {ms:>6.2f}% {iy:>6.2f}% {both:>6.2f}%{marker}")

    # Asimetrik tarama (best etrafinda)
    print(f"\n  Asimetrik tarama (best={best_combo[0]:.2f} etrafinda):")
    best_sym_both = best_both
    for oh in np.arange(best_combo[0] - 0.15, best_combo[0] + 0.16, 0.025):
        for oa in np.arange(best_combo[1] - 0.15, best_combo[1] + 0.16, 0.025):
            if abs(oh - oa) < 0.025:
                continue
            r = evaluate_offset(fold_data, oh, oa)
            both = 100 * r["both"] / r["n"]
            if both > best_both:
                best_both = both
                best_combo = (oh, oa)
                ms = 100 * r["ms"] / r["n"]
                iy = 100 * r["iy"] / r["n"]
                print(f"  {oh:>6.3f} {oa:>6.3f} {ms:>6.2f}% {iy:>6.2f}% {both:>6.2f}%  <- yeni best")

    # Baseline ile karsilastirma
    baseline = evaluate_offset(fold_data, 0.5, 0.5)
    base_both = 100 * baseline["both"] / baseline["n"]

    print("\n" + "=" * 60)
    print(" SONUC")
    print("=" * 60)
    print(f"  Baseline (offset=0.5, round):")
    print(f"    MS={100*baseline['ms']/baseline['n']:.2f}%  "
          f"IY={100*baseline['iy']/baseline['n']:.2f}%  Both={base_both:.2f}%")
    print(f"\n  EN IYI: offset_h={best_combo[0]:.3f}, offset_a={best_combo[1]:.3f}")
    best_r = evaluate_offset(fold_data, best_combo[0], best_combo[1])
    print(f"    MS={100*best_r['ms']/best_r['n']:.2f}%  "
          f"IY={100*best_r['iy']/best_r['n']:.2f}%  Both={100*best_r['both']/best_r['n']:.2f}%")
    print(f"  Both kazanc: +{best_both - base_both:.2f}pp")

    return 0


if __name__ == "__main__":
    sys.exit(main())
