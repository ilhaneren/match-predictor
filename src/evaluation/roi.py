"""ROI / Value bet degerlendirmesi.

Sorular:
  1. Model en olasi outcome'a bahis yapsak, kar eder mi?
  2. "Value bet" stratejisi (model olasiligi > piyasa implied) ne kazandirir?
  3. Hangi pazarlarda (1X2, Over/Under) model bookmaker'i geciyor?

Onemli: Bookmaker'lar marj (%5-7) alir. Modelin bunu yenmesi icin tahminlerin
hem dogru hem **kalibre** olmasi gerekir.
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
TRAIN_SEASONS = ("2021-22", "2022-23", "2023-24", "2024-25")
MAX_GOALS = 7
STAKE = 1.0  # her bahis sabit 1 birim


def joint_distribution(lh1h, lh1a, lh2h, lh2a):
    x = np.arange(MAX_GOALS + 1)
    p1_h = poisson.pmf(x, max(lh1h, 1e-3))
    p1_a = poisson.pmf(x, max(lh1a, 1e-3))
    p2_h = poisson.pmf(x, max(lh2h, 1e-3))
    p2_a = poisson.pmf(x, max(lh2a, 1e-3))
    p1 = np.outer(p1_h, p1_a)
    p2 = np.outer(p2_h, p2_a)
    return p1[:, :, None, None] * p2[None, None, :, :]


def outcome_probs(joint):
    """P(ev), P(beraberlik), P(deplasman) — joint'ten."""
    P_H1 = joint.sum(axis=(2, 3))
    P_H2 = joint.sum(axis=(0, 1))
    P_MS_h = np.convolve(P_H1.sum(axis=1), P_H2.sum(axis=1))
    P_MS_a = np.convolve(P_H1.sum(axis=0), P_H2.sum(axis=0))
    ms = np.outer(P_MS_h, P_MS_a)
    p_h = float(np.tril(ms, -1).sum())
    p_d = float(np.diag(ms).sum())
    p_a = float(np.triu(ms, 1).sum())
    return p_h, p_d, p_a


def over_under_probs(joint, line=2):
    """P(toplam > line), P(toplam <= line). Line=2 means Over 2.5."""
    P_H1 = joint.sum(axis=(2, 3))
    P_H2 = joint.sum(axis=(0, 1))
    P_MS_h = np.convolve(P_H1.sum(axis=1), P_H2.sum(axis=1))
    P_MS_a = np.convolve(P_H1.sum(axis=0), P_H2.sum(axis=0))
    P_total = np.convolve(P_MS_h, P_MS_a)
    p_over = float(P_total[line + 1:].sum())
    return p_over, 1.0 - p_over


def simulate(test_df, model_probs_list, market):
    """Birden cok strateji simulasyonu."""
    if market == "1X2":
        outcomes = ["H", "D", "A"]
        odds_cols = ["b365h", "b365d", "b365a"]
        actual_col = "ftr"
        def get_actual(row): return row["ftr"]
    elif market == "OU25":
        outcomes = ["O", "U"]
        odds_cols = ["b365_o25", "b365_u25"]
        def get_actual(row): return "O" if (row["fthg"] + row["ftag"]) > 2.5 else "U"
    else:
        raise ValueError(market)

    strategies = {
        "Argmax (en olasi)":   {"type": "argmax"},
        "Value bet (edge>0%)": {"type": "value", "min_edge": 0.0},
        "Value bet (edge>5%)": {"type": "value", "min_edge": 0.05},
        "Value bet (edge>10%)": {"type": "value", "min_edge": 0.10},
        "Kelly (full)":         {"type": "kelly", "fraction": 1.0},
        "Half Kelly":           {"type": "kelly", "fraction": 0.5},
    }
    results = {name: defaultdict(float) for name in strategies}

    for i, row in test_df.reset_index(drop=True).iterrows():
        probs = model_probs_list[i]
        if market == "1X2":
            model_pr = [probs["p_home"], probs["p_draw"], probs["p_away"]]
        else:
            model_pr = [probs["p_over"], probs["p_under"]]

        market_odds = [row[c] for c in odds_cols]
        if any(pd.isna(o) for o in market_odds):
            continue
        actual = get_actual(row)

        # Tum stratejileri uygula
        for name, cfg in strategies.items():
            r = results[name]
            if cfg["type"] == "argmax":
                best = int(np.argmax(model_pr))
                r["bets"] += 1
                r["staked"] += STAKE
                if outcomes[best] == actual:
                    r["wins"] += 1
                    r["returned"] += STAKE * market_odds[best]
            elif cfg["type"] == "value":
                for j, (p, o, oc) in enumerate(zip(model_pr, market_odds, outcomes)):
                    ev = p * o - 1.0
                    if ev > cfg["min_edge"]:
                        r["bets"] += 1
                        r["staked"] += STAKE
                        if oc == actual:
                            r["wins"] += 1
                            r["returned"] += STAKE * o
            elif cfg["type"] == "kelly":
                # Kelly: f* = (b*p - q) / b. Yalniz f* > 0 olan outcome'a bahis.
                # Bankroll = 100 birim varsayim, fraction Kelly.
                bankroll_unit = 100.0
                fraction = cfg["fraction"]
                for j, (p, o, oc) in enumerate(zip(model_pr, market_odds, outcomes)):
                    b = o - 1.0
                    q = 1.0 - p
                    f_star = (b * p - q) / b if b > 0 else 0.0
                    if f_star > 0:
                        stake = bankroll_unit * f_star * fraction
                        r["bets"] += 1
                        r["staked"] += stake
                        if oc == actual:
                            r["wins"] += 1
                            r["returned"] += stake * o

    for name, r in results.items():
        if r["staked"] > 0:
            r["profit"] = r["returned"] - r["staked"]
            r["roi"] = r["profit"] / r["staked"]
            r["win_rate"] = r["wins"] / r["bets"] if r["bets"] > 0 else 0
        else:
            r.update({"profit": 0, "roi": 0, "win_rate": 0})
    return results


def print_results(results, market_label):
    print(f"\n=== {market_label} ===")
    print(f"  {'Strateji':<22} {'Bahis#':>7} {'Kazanan':>8} {'Yatir':>7} {'Donus':>7} {'Kazanma %':>10} {'ROI':>9}")
    for name, r in results.items():
        if r["bets"] == 0:
            print(f"  {name:<22}    (hic bahis kosulu saglanmadi)")
            continue
        wr = r["win_rate"] * 100
        roi = r["roi"] * 100
        roi_marker = " ***" if roi > 0 else ""
        print(f"  {name:<22} {int(r['bets']):>7} {int(r['wins']):>8} {r['staked']:>7.0f} "
              f"{r['returned']:>7.0f} {wr:>9.1f}% {roi:>+7.2f}%{roi_marker}")


def compute_roi_results():
    """Tum ROI sonuclarini hesapla (UI cache'i icin yeniden kullanilabilir)."""
    df = pd.read_csv(FEATURE_PATH)
    df["match_date"] = pd.to_datetime(df["match_date"])
    models, feat_cols = train_models(df, TRAIN_SEASONS)
    test = df[df["season"] == TEST_SEASON].reset_index(drop=True)

    X = test[feat_cols]
    preds = {t: models[t].predict(X) for t in TARGETS}
    model_probs: list[dict] = []
    for i in range(len(test)):
        joint = joint_distribution(preds["h1_h"][i], preds["h1_a"][i],
                                   preds["h2_h"][i], preds["h2_a"][i])
        p_h, p_d, p_a = outcome_probs(joint)
        p_o, p_u = over_under_probs(joint)
        model_probs.append({"p_home": p_h, "p_draw": p_d, "p_away": p_a,
                            "p_over": p_o, "p_under": p_u})
    return {
        "1X2": simulate(test, model_probs, market="1X2"),
        "OU25": simulate(test, model_probs, market="OU25"),
        "test_size": len(test),
    }


def main() -> int:
    print(f"Egitim sezonlari: {TRAIN_SEASONS}")
    print(f"Test sezonu:     {TEST_SEASON}\n")
    results = compute_roi_results()
    print(f"Test seti: {results['test_size']} mac\n")
    print("=" * 78)
    print(" ROI / VALUE BET DEGERLENDIRMESI  (sabit 1 birim stake)")
    print("=" * 78)
    print_results(results["1X2"], "1X2 pazari")
    print_results(results["OU25"], "Over/Under 2.5 pazari")

    print("\n" + "=" * 78)
    print(" YORUMLAMA")
    print("=" * 78)
    print("  ROI > 0   : Model bookmaker'i geciyor (uzun vadede kar)")
    print("  ROI -5%   : Bookmaker'a yaklaşik margin kadar kaybetme — model 'piyasa kadar'")
    print("  ROI <-10% : Model gercekten yetersiz veya stratejik hata")
    print()
    print("  'Edge > X%' demek: sadece (model_prob * market_odds - 1) > X olan maclara bahis.")
    print("  Yuksek edge esigi -> daha az bahis, daha kaliteli secimler.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
