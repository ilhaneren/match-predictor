"""Ensemble (XGBoost + LightGBM) walking-forward validation.

Iki modelin lambda tahminlerinin ortalamasi alinir. Bu, farklı yapidaki
modellerin "bias-variance" denegesini yapar:
  * XGBoost: level-wise growth, daha temkinli
  * LightGBM: leaf-wise growth, daha agresif
  * Ortalama: ikisinin guclu yanlarini birlestirir
"""
from __future__ import annotations

import sys
from collections import defaultdict

import pandas as pd

from src.evaluation.walk_forward import FOLDS
from src.features.build import FEATURE_PATH
from src.models.lgb_train import train_lgb_models
from src.models.xgb_backtest import expected_rounded, joint_predict
from src.models.xgb_train import TARGETS, train_models


def evaluate_fold_ensemble(df: pd.DataFrame, train_seasons: tuple[str, ...],
                           test_season: str) -> dict:
    xgb_models, feat_cols = train_models(df, train_seasons, with_extras=False)
    lgb_models, _ = train_lgb_models(df, train_seasons, with_extras=False)

    test = df[df["season"] == test_season].reset_index(drop=True)
    X = test[feat_cols]

    # Lambda ortalamasi (her hedef icin)
    preds = {}
    for t in TARGETS:
        xgb_p = xgb_models[t].predict(X)
        lgb_p = lgb_models[t].predict(X)
        preds[t] = (xgb_p + lgb_p) / 2.0

    m = defaultdict(int)
    m["test_season"] = test_season
    m["n"] = len(test)

    for i, row in test.iterrows():
        lams = (preds["h1_h"][i], preds["h1_a"][i], preds["h2_h"][i], preds["h2_a"][i])
        iy_h, iy_a, ms_h, ms_a = joint_predict(*lams)
        _, _, ems_h, ems_a = expected_rounded(*lams)

        act_iy = (int(row["hthg"]), int(row["htag"]))
        act_ms = (int(row["fthg"]), int(row["ftag"]))

        m["ms_argmax"]   += int((ms_h, ms_a) == act_ms)
        m["iy_argmax"]   += int((iy_h, iy_a) == act_iy)
        m["both_argmax"] += int((iy_h, iy_a) == act_iy and (ms_h, ms_a) == act_ms)
        m["ms_expected"] += int((ems_h, ems_a) == act_ms)

        def outcome(h, a): return "H" if h > a else "A" if h < a else "D"
        m["ms_1x2_argmax"]   += int(outcome(ms_h, ms_a) == row["ftr"])
        m["ms_1x2_expected"] += int(outcome(ems_h, ems_a) == row["ftr"])
    return dict(m)


def main() -> int:
    df = pd.read_csv(FEATURE_PATH)
    df["match_date"] = pd.to_datetime(df["match_date"])

    print("=" * 78)
    print(" ENSEMBLE WALKING-FORWARD  (XGBoost + LightGBM lambda ortalamasi)")
    print("=" * 78)

    results = []
    for test_season, train_seasons in FOLDS:
        print(f"\n--- Fold: train={train_seasons} -> test={test_season} ---")
        r = evaluate_fold_ensemble(df, train_seasons, test_season)
        results.append(r)

    print("\n" + "=" * 78)
    print(" OZET — sezon bazinda")
    print("=" * 78)
    print(f"  {'Sezon':<10} {'N':>5} {'MS exact':>10} {'IY exact':>10} {'IY+MS':>10} "
          f"{'MS 1X2':>10} {'MS exp.':>10} {'1X2 exp.':>10}")
    for r in results:
        n = r["n"]
        print(f"  {r['test_season']:<10} {n:>5} "
              f"{r['ms_argmax']/n*100:>9.2f}% "
              f"{r['iy_argmax']/n*100:>9.2f}% "
              f"{r['both_argmax']/n*100:>9.2f}% "
              f"{r['ms_1x2_argmax']/n*100:>9.2f}% "
              f"{r['ms_expected']/n*100:>9.2f}% "
              f"{r['ms_1x2_expected']/n*100:>9.2f}%")

    print("\n  " + "-" * 76)
    total_n = sum(r["n"] for r in results)
    for label, key in [("MS exact (argmax)", "ms_argmax"),
                        ("IY exact",          "iy_argmax"),
                        ("IY+MS exact (***)", "both_argmax"),
                        ("MS 1X2 (argmax)",   "ms_1x2_argmax"),
                        ("MS exact (expected)", "ms_expected"),
                        ("MS 1X2 (expected)",   "ms_1x2_expected")]:
        total_correct = sum(r[key] for r in results)
        pct = 100 * total_correct / total_n
        print(f"  Aggregate {label:<22}  {pct:.2f}% ({total_correct} / {total_n})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
