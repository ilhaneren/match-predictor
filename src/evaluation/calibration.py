"""Model kalibrasyon analizi.

Sorular:
  1. Modelin %60 dedigi maclarin gercekten %60'i kazaniyor mu?
  2. Brier score ve log loss ile genel olasilik kalitesi
  3. Reliability diagram: tahmin olasiligi vs gercek frekans
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy.stats import poisson

from src.evaluation.roi import (
    TEST_SEASON,
    TRAIN_SEASONS,
    joint_distribution,
    outcome_probs,
    over_under_probs,
)
from src.features.build import FEATURE_PATH
from src.models.xgb_train import TARGETS, train_models


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Binary Brier: mean((p - y)^2). 0 = mukemmel, 0.25 = random."""
    return float(np.mean((y_prob - y_true) ** 2))


def log_loss(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-15) -> float:
    """Binary log loss."""
    p = np.clip(y_prob, eps, 1 - eps)
    return float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))


def reliability_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10):
    """Olasilik bin'leri icin gercek frekans hesapla.

    Donus: (bin_centers, observed_freq, mean_predicted, bin_counts)
    """
    bins = np.linspace(0, 1, n_bins + 1)
    bin_idx = np.digitize(y_prob, bins) - 1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

    centers, observed, predicted, counts = [], [], [], []
    for b in range(n_bins):
        mask = bin_idx == b
        if mask.sum() == 0:
            continue
        centers.append((bins[b] + bins[b + 1]) / 2)
        observed.append(float(y_true[mask].mean()))
        predicted.append(float(y_prob[mask].mean()))
        counts.append(int(mask.sum()))
    return (np.array(centers), np.array(observed),
            np.array(predicted), np.array(counts))


def compute_calibration():
    """Test sezonunda kalibrasyon metriklerini hesapla."""
    df = pd.read_csv(FEATURE_PATH)
    df["match_date"] = pd.to_datetime(df["match_date"])
    models, feat_cols = train_models(df, TRAIN_SEASONS)
    test = df[df["season"] == TEST_SEASON].reset_index(drop=True)

    X = test[feat_cols]
    preds = {t: models[t].predict(X) for t in TARGETS}

    rows = []
    for i in range(len(test)):
        joint = joint_distribution(preds["h1_h"][i], preds["h1_a"][i],
                                   preds["h2_h"][i], preds["h2_a"][i])
        p_h, p_d, p_a = outcome_probs(joint)
        p_o, p_u = over_under_probs(joint)
        rows.append({"p_home": p_h, "p_draw": p_d, "p_away": p_a,
                     "p_over": p_o, "p_under": p_u})
    probs = pd.DataFrame(rows)
    probs["actual_home"] = (test["ftr"] == "H").astype(int).values
    probs["actual_draw"] = (test["ftr"] == "D").astype(int).values
    probs["actual_away"] = (test["ftr"] == "A").astype(int).values
    probs["actual_over"] = ((test["fthg"] + test["ftag"]) > 2.5).astype(int).values

    markets = {}
    for label, p_col, y_col in [
        ("1X2: Ev sahibi galibiyeti", "p_home", "actual_home"),
        ("1X2: Beraberlik", "p_draw", "actual_draw"),
        ("1X2: Deplasman galibiyeti", "p_away", "actual_away"),
        ("O/U 2.5: Over",  "p_over",  "actual_over"),
    ]:
        y = probs[y_col].values
        p = probs[p_col].values
        markets[label] = {
            "brier": brier_score(y, p),
            "log_loss": log_loss(y, p),
            "n": len(y),
            "base_rate": float(y.mean()),
            "mean_pred": float(p.mean()),
            "bins": reliability_bins(y, p, n_bins=10),
        }
    return markets


def print_table(markets: dict) -> None:
    print(f"{'Market':<32} {'N':>5} {'Brier':>7} {'LogLoss':>9} {'Gercek %':>9} {'Tahmin %':>9}")
    for label, m in markets.items():
        print(f"{label:<32} {m['n']:>5} {m['brier']:>7.4f} {m['log_loss']:>9.4f} "
              f"{m['base_rate']*100:>8.1f}% {m['mean_pred']*100:>8.1f}%")


def main() -> int:
    print(f"Egitim: {TRAIN_SEASONS}, Test: {TEST_SEASON}\n")
    markets = compute_calibration()

    print("=" * 78)
    print(" KALIBRASYON METRIKLERI")
    print("=" * 78)
    print_table(markets)

    print("\n" + "=" * 78)
    print(" RELIABILITY: TAHMIN BIN -> GERCEK FREKANS (1X2: Ev galibiyeti)")
    print("=" * 78)
    centers, obs, pred, cnts = markets["1X2: Ev sahibi galibiyeti"]["bins"]
    print(f"  {'Tahmin araligi':<18} {'Mac sayisi':>11} {'Ort.tahmin':>11} {'Gercek %':>10}")
    for c, o, p, n in zip(centers, obs, pred, cnts):
        marker = ""
        if abs(o - p) > 0.05:
            marker = "  *** sapma"
        print(f"  {c-0.05:.2f}-{c+0.05:.2f}     {n:>11} {p*100:>10.1f}% {o*100:>9.1f}%{marker}")

    print("\n" + "=" * 78)
    print(" YORUMLAMA")
    print("=" * 78)
    print("  Brier < 0.20: kabul edilebilir   Brier < 0.18: iyi   Brier < 0.16: cok iyi")
    print("  Gercek %% ≈ Tahmin %% olmali. Sapma >5%% kalibre bozuk.")
    print("  Bookmaker margin'i nedeniyle bizim tahminlerimiz biraz yuksek olabilir.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
