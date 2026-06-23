"""Walking-forward validation.

Her test sezonu icin, **yalnizca o sezondan onceki maclar** ile model egitilir
ve o sezonda test edilir. Boylece:
  * Sezon-spesifik varyansi gozlemleriz (tek sezona bagimli olmadigimiz dogrulanir)
  * Modelin zaman icinde davraninisinin nasil degistigini goruruz
  * 5 sezonluk verimizden 4 ayri "leakage-siz" test seti elde ederiz

Test sezonlari: 2022-23, 2023-24, 2024-25, 2025-26
Egitim: her test sezonundan once gelen tum sezonlar
"""
from __future__ import annotations

import sys
from collections import defaultdict

import pandas as pd

from src.evaluation.roi import (
    joint_distribution,
    outcome_probs,
    over_under_probs,
)
from src.features.build import FEATURE_PATH
from src.models.xgb_backtest import expected_rounded, joint_predict
from src.models.xgb_train import TARGETS, train_models

# Olasi test sezonlari (kronolojik sira). Yalniz o sezondan onceki sezonlarla egitilecek.
FOLDS = [
    ("2022-23", ("2017-18", "2018-19", "2021-22")),
    ("2023-24", ("2017-18", "2018-19", "2021-22", "2022-23")),
    ("2024-25", ("2017-18", "2018-19", "2021-22", "2022-23", "2023-24")),
    ("2025-26", ("2017-18", "2018-19", "2021-22", "2022-23", "2023-24", "2024-25")),
]


def evaluate_fold(df: pd.DataFrame, train_seasons: tuple[str, ...], test_season: str) -> dict:
    """Bir fold'un sonuclarini hesapla."""
    models, feat_cols = train_models(df, train_seasons, with_extras=False)
    test = df[df["season"] == test_season].reset_index(drop=True)
    X = test[feat_cols]
    preds = {t: models[t].predict(X) for t in TARGETS}

    metrics = defaultdict(int)
    metrics["test_season"] = test_season
    metrics["train_seasons"] = ", ".join(train_seasons)
    metrics["n"] = len(test)

    for i, row in test.iterrows():
        lams = (preds["h1_h"][i], preds["h1_a"][i], preds["h2_h"][i], preds["h2_a"][i])
        # Joint argmax
        iy_h, iy_a, ms_h, ms_a = joint_predict(*lams)
        # Expected rounded
        eiy_h, eiy_a, ems_h, ems_a = expected_rounded(*lams)

        act_iy = (int(row["hthg"]), int(row["htag"]))
        act_ms = (int(row["fthg"]), int(row["ftag"]))

        if (ms_h, ms_a) == act_ms:
            metrics["ms_argmax"] += 1
        if (iy_h, iy_a) == act_iy:
            metrics["iy_argmax"] += 1
        if (iy_h, iy_a) == act_iy and (ms_h, ms_a) == act_ms:
            metrics["both_argmax"] += 1
        if (ems_h, ems_a) == act_ms:
            metrics["ms_expected"] += 1

        # 1X2 dogrulugu (joint argmax)
        def outcome(h, a):
            return "H" if h > a else "A" if h < a else "D"
        if outcome(ms_h, ms_a) == row["ftr"]:
            metrics["ms_1x2_argmax"] += 1
        if outcome(ems_h, ems_a) == row["ftr"]:
            metrics["ms_1x2_expected"] += 1

    return dict(metrics)


def compute_walk_forward_results() -> list[dict]:
    """Tum fold'lari calistir ve sonuc listesi don (UI cache icin)."""
    df = pd.read_csv(FEATURE_PATH)
    df["match_date"] = pd.to_datetime(df["match_date"])
    results = []
    for test_season, train_seasons in FOLDS:
        r = evaluate_fold(df, train_seasons, test_season)
        results.append(r)
    return results


def main() -> int:
    print("=" * 78)
    print(" WALKING-FORWARD VALIDATION")
    print(" Her sezon, sadece kendisinden onceki maclar uzerinde egitilmis modelle test")
    print("=" * 78)

    results = compute_walk_forward_results()

    print("\n" + "=" * 78)
    print(" OZET — sezon bazinda dogruluk")
    print("=" * 78)
    print(f"  {'Sezon':<10} {'N':>5} {'MS exact':>10} {'IY exact':>10} {'IY+MS':>10} "
          f"{'MS 1X2':>10} {'MS exp.':>10} {'1X2 exp.':>10}")
    for r in results:
        n = r["n"]
        if n == 0:
            continue
        print(f"  {r['test_season']:<10} {n:>5} "
              f"{r['ms_argmax']/n*100:>9.2f}% "
              f"{r['iy_argmax']/n*100:>9.2f}% "
              f"{r['both_argmax']/n*100:>9.2f}% "
              f"{r['ms_1x2_argmax']/n*100:>9.2f}% "
              f"{r['ms_expected']/n*100:>9.2f}% "
              f"{r['ms_1x2_expected']/n*100:>9.2f}%")

    # Aggregate (ağırlıklı ortalama — mac sayısıyla)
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

    print("\n" + "=" * 78)
    print(" YORUM")
    print("=" * 78)
    print("  Aggregate degerler **tek bir sezon yerine 4 sezonun ortalamasi** — daha sağlam.")
    print("  Sezonlar arasi cok yuksek varyans (>2pp) varsa model unstable.")
    print("  Erken sezonlar (2022-23) az egitim verisiyle (sadece 1 sezon) test edildi —")
    print("  bu yuzden dusuk performans normal.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
