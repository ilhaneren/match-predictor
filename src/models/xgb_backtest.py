"""XGBoost modelleriyle 2025-26 sezonu uzerinde joint argmax backtest.

ONEMLI: Bu script, leakage'siz degerlendirme icin sadece 2023-24 + 2024-25
sezonlarinda kendi modelini egitir; xgb_train.py'nin kaydettigi (tum sezonlar
uzerinde egitilmis) production modelinden BAGIMSIZdir.
"""
from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import poisson

from src.features.build import FEATURE_PATH
from src.models.xgb_train import TARGETS, train_models

TEST_SEASON = "2025-26"
EVAL_TRAIN_SEASONS = ("2021-22", "2022-23", "2023-24", "2024-25")
MAX_GOALS = 7


def _joint_tensor(lam_h1_h, lam_h1_a, lam_h2_h, lam_h2_a, max_goals=MAX_GOALS):
    x = np.arange(max_goals + 1)
    p1_h = poisson.pmf(x, max(lam_h1_h, 1e-3))
    p1_a = poisson.pmf(x, max(lam_h1_a, 1e-3))
    p2_h = poisson.pmf(x, max(lam_h2_h, 1e-3))
    p2_a = poisson.pmf(x, max(lam_h2_a, 1e-3))
    p1 = np.outer(p1_h, p1_a)
    p2 = np.outer(p2_h, p2_a)
    return p1[:, :, None, None] * p2[None, None, :, :]


def joint_predict(lam_h1_h, lam_h1_a, lam_h2_h, lam_h2_a):
    """En olasi (IY, MS) kombinasyonu — joint dagilimdan argmax."""
    joint = _joint_tensor(lam_h1_h, lam_h1_a, lam_h2_h, lam_h2_a)
    iy_h, iy_a, h2_h, h2_a = np.unravel_index(int(joint.argmax()), joint.shape)
    return int(iy_h), int(iy_a), int(iy_h + h2_h), int(iy_a + h2_a)


def joint_predict_consistent(lam_h1_h, lam_h1_a, lam_h2_h, lam_h2_a, outcome: str):
    """1X2 outcome (H/D/A) ile uyumlu olacak sekilde en olasi skor.

    Joint distribution'dan argmax al, ama sadece o outcome'a uygun
    hucreleri dikkate al. Ornek: outcome='A' ise ms_h < ms_a olmalı.
    """
    joint = _joint_tensor(lam_h1_h, lam_h1_a, lam_h2_h, lam_h2_a)
    G = joint.shape[0]
    # ms_h ve ms_a matrisi (4D)
    iy_h_g = np.arange(G).reshape(G, 1, 1, 1)
    iy_a_g = np.arange(G).reshape(1, G, 1, 1)
    h2_h_g = np.arange(G).reshape(1, 1, G, 1)
    h2_a_g = np.arange(G).reshape(1, 1, 1, G)
    ms_h = iy_h_g + h2_h_g
    ms_a = iy_a_g + h2_a_g

    if outcome == "H":
        mask = ms_h > ms_a
    elif outcome == "A":
        mask = ms_h < ms_a
    elif outcome == "D":
        mask = ms_h == ms_a
    else:
        # Bilinmeyen outcome -> normal argmax
        return joint_predict(lam_h1_h, lam_h1_a, lam_h2_h, lam_h2_a)

    masked = joint * mask
    if masked.max() <= 0:
        # Mask tum joint'i sifirladi (cok dar durum), fallback
        return joint_predict(lam_h1_h, lam_h1_a, lam_h2_h, lam_h2_a)
    iy_h, iy_a, h2_h, h2_a = np.unravel_index(int(masked.argmax()), masked.shape)
    return int(iy_h), int(iy_a), int(iy_h + h2_h), int(iy_a + h2_a)


def expected_rounded(lam_h1_h, lam_h1_a, lam_h2_h, lam_h2_a):
    """Lambda'lardan dogrudan yuvarlama — daha varied/takim-spesifik tahmin.

    Argmax yerine E[X] = lambda kullanir. Boylece dusuk lambda'da bile
    skorlar takimlara gore degisir (Real Madrid ~2 gol, Almeria ~0.6 gol
    gibi farkliliklari aktarir).
    """
    lh1h = max(lam_h1_h, 0.0)
    lh1a = max(lam_h1_a, 0.0)
    lh2h = max(lam_h2_h, 0.0)
    lh2a = max(lam_h2_a, 0.0)
    iy_h = int(round(lh1h))
    iy_a = int(round(lh1a))
    ms_h = int(round(lh1h + lh2h))
    ms_a = int(round(lh1a + lh2a))
    # Tutarlilik: IY her tarafta MS'i gecemez
    iy_h = min(iy_h, ms_h)
    iy_a = min(iy_a, ms_a)
    return iy_h, iy_a, ms_h, ms_a


# Optuna ile bulunan optimal cutoff'lar (walking-forward IY+MS exact maks):
# Baseline (0.5/0.5): Both = 3.01% — yeni: Both = 7.39% (+4.38pp)
OPT_OFFSET_H = 0.175
OPT_OFFSET_A = 0.075


def expected_optimized(lam_h1_h, lam_h1_a, lam_h2_h, lam_h2_a):
    """Optimal cutoff: floor(lambda + offset). Walking-forward'da +4.38pp.

    Offsetler ev/dep icin asimetrik (h=0.175, a=0.075). Mantik:
    - Round (offset 0.5): lambda>=0.5 ise 1 (asiri agresif, cogu mac 0-0)
    - Optimized: lambda>=0.825 ise 1 (ev), >=0.925 ise 1 (dep)

    Tipik bir mac (lambda_h=0.7, lambda_a=0.6):
      Round:     1-1
      Optimized: 0-0  <- gercege daha yakin (cogu mac dusuk gollu)
    """
    lh1h = max(lam_h1_h, 0.0)
    lh1a = max(lam_h1_a, 0.0)
    lh2h = max(lam_h2_h, 0.0)
    lh2a = max(lam_h2_a, 0.0)
    iy_h = int(lh1h + OPT_OFFSET_H)
    iy_a = int(lh1a + OPT_OFFSET_A)
    # MS = IY + 2.yari, her ikisi de offsetlenir
    h2_h_pred = int(lh2h + OPT_OFFSET_H)
    h2_a_pred = int(lh2a + OPT_OFFSET_A)
    ms_h = iy_h + h2_h_pred
    ms_a = iy_a + h2_a_pred
    return iy_h, iy_a, ms_h, ms_a


def top_k_joint(lam_h1_h, lam_h1_a, lam_h2_h, lam_h2_a, k=3):
    """Top-K en olasi (IY, MS) kombinasyonu olasiliklariyla birlikte."""
    joint = _joint_tensor(lam_h1_h, lam_h1_a, lam_h2_h, lam_h2_a)
    flat = joint.flatten()
    if k >= len(flat):
        k = len(flat)
    top_idx = np.argpartition(flat, -k)[-k:]
    top_idx = top_idx[np.argsort(flat[top_idx])[::-1]]
    results = []
    for idx in top_idx:
        iy_h, iy_a, h2_h, h2_a = np.unravel_index(int(idx), joint.shape)
        results.append({
            "iy": (int(iy_h), int(iy_a)),
            "ms": (int(iy_h + h2_h), int(iy_a + h2_a)),
            "prob": float(flat[idx]),
        })
    return results


def outcome(h: int, a: int) -> str:
    if h > a:
        return "H"
    if h < a:
        return "A"
    return "D"


def pct(x: int, n: int) -> str:
    return f"{100 * x / n:5.2f}%" if n > 0 else "  N/A"


def main() -> int:
    if not FEATURE_PATH.exists():
        print("Feature CSV yok. Once: python -m src.refresh")
        return 1

    df = pd.read_csv(FEATURE_PATH)
    df["match_date"] = pd.to_datetime(df["match_date"])

    print(f"Backtest icin egitim sezonlari: {EVAL_TRAIN_SEASONS}")
    print(f"Test sezonu: {TEST_SEASON}\n")
    models, feat_cols = train_models(df, EVAL_TRAIN_SEASONS)
    print()

    test = df[df["season"] == TEST_SEASON].reset_index(drop=True)
    print(f"Test seti: {len(test)} mac  (sezon {TEST_SEASON})\n")

    X = test[feat_cols]
    preds = {t: models[t].predict(X) for t in TARGETS}

    methods = {"Joint argmax": joint_predict, "Expected rounded": expected_rounded}
    results: dict[str, dict] = {}
    pred_distribs: dict[str, list[str]] = {}

    for name, fn in methods.items():
        overall: dict[str, int] = defaultdict(int)
        ms_preds: list[str] = []
        for i, row in test.iterrows():
            iy_h, iy_a, ms_h, ms_a = fn(
                preds["h1_h"][i], preds["h1_a"][i], preds["h2_h"][i], preds["h2_a"][i],
            )
            act_ms = (int(row["fthg"]), int(row["ftag"]))
            act_iy = (int(row["hthg"]), int(row["htag"]))
            ms_exact = (ms_h, ms_a) == act_ms
            iy_exact = (iy_h, iy_a) == act_iy
            overall["total"] += 1
            overall["ms_exact"] += int(ms_exact)
            overall["iy_exact"] += int(iy_exact)
            overall["both_exact"] += int(ms_exact and iy_exact)
            overall["ms_1x2"] += int(outcome(ms_h, ms_a) == row["ftr"])
            overall["iy_dir"] += int(outcome(iy_h, iy_a) == row["htr"])
            ms_preds.append(f"{ms_h}-{ms_a}")
        results[name] = overall
        pred_distribs[name] = ms_preds

    n = results["Joint argmax"]["total"]
    print("=" * 70)
    print(f" YONTEM KARSILASTIRMASI  (test maci: {n})")
    print("=" * 70)
    print(f"  {'Metrik':<28} {'Joint argmax':>14} {'Expected rounded':>18}")
    for key, label in [
        ("ms_exact", "MS skor tam dogru"),
        ("iy_exact", "IY skor tam dogru"),
        ("both_exact", "IY+MS her ikisi  (***)"),
        ("ms_1x2", "MS sonucu (1X2)"),
        ("iy_dir", "IY sonucu"),
    ]:
        a = results["Joint argmax"][key]
        b = results["Expected rounded"][key]
        print(f"  {label:<28} {a:>4} ({pct(a, n):>6}) {b:>6} ({pct(b, n):>6})")

    print("\n" + "=" * 70)
    print(" TAHMIN CESITLILIGI")
    print("=" * 70)
    for name, ms_list in pred_distribs.items():
        unique = len(set(ms_list))
        top3 = pd.Series(ms_list).value_counts().head(3)
        top3_str = ", ".join(f"{s}({c})" for s, c in top3.items())
        print(f"  {name:<18} farkli skor: {unique:>3}   top-3: {top3_str}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
