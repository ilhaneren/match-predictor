"""Meta-stacking: XGBoost lambda tahminleri + bookmaker odds -> direct 1X2.

Level 1 (base): XGBoost Poisson 4 model (h1_h, h1_a, h2_h, h2_a lambdas)
Level 2 (meta): Logistic Regression — bu lambda + odds + ratings'i 1X2'ye cevirir

Avantaj: Joint argmax heuristic'i bypass eder; 1X2 dogrudan kalibre olur.
Test sonucu pozitif ise UI'ya "1X2 dedicated" tahmin yontemi olarak eklenir.
"""
from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.stats import poisson

from src.features.build import FEATURE_PATH

MAX_GOALS = 7


def joint_1x2_probs(lh1h, lh1a, lh2h, lh2a):
    """Joint dağılımdan marjinal 1X2 olasiliklari."""
    x = np.arange(MAX_GOALS + 1)
    p1_h = poisson.pmf(x, max(lh1h, 1e-3))
    p1_a = poisson.pmf(x, max(lh1a, 1e-3))
    p2_h = poisson.pmf(x, max(lh2h, 1e-3))
    p2_a = poisson.pmf(x, max(lh2a, 1e-3))
    p_ms_h = np.convolve(p1_h, p2_h)
    p_ms_a = np.convolve(p1_a, p2_a)
    ms = np.outer(p_ms_h, p_ms_a)
    return float(np.tril(ms, -1).sum()), float(np.diag(ms).sum()), float(np.triu(ms, 1).sum())


def build_meta_features(test_df: pd.DataFrame, preds: dict) -> pd.DataFrame:
    """Meta-model icin ozellik matrisi."""
    rows = []
    for i, row in test_df.reset_index(drop=True).iterrows():
        p_h, p_d, p_a = joint_1x2_probs(
            preds["h1_h"][i], preds["h1_a"][i],
            preds["h2_h"][i], preds["h2_a"][i],
        )
        lam_total_home = preds["h1_h"][i] + preds["h2_h"][i]
        lam_total_away = preds["h1_a"][i] + preds["h2_a"][i]
        rows.append({
            "xgb_p_home": p_h, "xgb_p_draw": p_d, "xgb_p_away": p_a,
            "lam_home": lam_total_home, "lam_away": lam_total_away,
            "lam_diff": lam_total_home - lam_total_away,
            "lam_total": lam_total_home + lam_total_away,
            "book_p_home": row.get("odds_p_home", np.nan),
            "book_p_draw": row.get("odds_p_draw", np.nan),
            "book_p_away": row.get("odds_p_away", np.nan),
            "book_p_home_pin": row.get("odds_p_home_pin", np.nan),
            "book_p_away_pin": row.get("odds_p_away_pin", np.nan),
            "elo_diff": row.get("elo_diff", 0.0),
            "berrar_exp_diff": row.get("berrar_exp_diff", 0.0),
        })
    df = pd.DataFrame(rows)
    # NaN handling: once median, sonra 0 (eğer median bile NaN ise)
    return df.fillna(df.median()).fillna(0)


def evaluate_meta_fold(df: pd.DataFrame, train_seasons, test_season):
    """Bir fold'da meta-stacking 1X2 dogrulugunu hesapla."""
    from src.models.xgb_train import TARGETS, train_models  # lazy
    base_models, feat_cols = train_models(df, train_seasons, with_extras=False)

    # Train meta on train_seasons (lambda predictions on training set)
    train_df = df[df["season"].isin(train_seasons)].reset_index(drop=True)
    X_train_base = train_df[feat_cols]
    preds_train = {t: base_models[t].predict(X_train_base) for t in TARGETS}
    meta_X_train = build_meta_features(train_df, preds_train)
    y_train = train_df["ftr"].values

    scaler = StandardScaler()
    meta_X_train_scaled = scaler.fit_transform(meta_X_train)
    meta = LogisticRegression(max_iter=2000, C=1.0)
    meta.fit(meta_X_train_scaled, y_train)

    # Test
    test = df[df["season"] == test_season].reset_index(drop=True)
    X_test_base = test[feat_cols]
    preds_test = {t: base_models[t].predict(X_test_base) for t in TARGETS}
    meta_X_test = build_meta_features(test, preds_test)
    meta_X_test_scaled = scaler.transform(meta_X_test)
    meta_pred = meta.predict(meta_X_test_scaled)

    correct = int((meta_pred == test["ftr"].values).sum())
    return {
        "test_season": test_season,
        "n": len(test),
        "meta_1x2_correct": correct,
        "meta_1x2_pct": 100 * correct / len(test),
    }


def main() -> int:
    from src.evaluation.walk_forward import FOLDS  # lazy
    df = pd.read_csv(FEATURE_PATH)
    df["match_date"] = pd.to_datetime(df["match_date"])

    print("=" * 70)
    print(" META-STACKING (XGBoost lambdas + odds -> Logistic 1X2)")
    print("=" * 70)

    results = []
    for test_season, train_seasons in FOLDS:
        print(f"\n--- Fold: {test_season} ---")
        r = evaluate_meta_fold(df, train_seasons, test_season)
        print(f"  Meta 1X2: {r['meta_1x2_correct']}/{r['n']} = {r['meta_1x2_pct']:.2f}%")
        results.append(r)

    total_n = sum(r["n"] for r in results)
    total_correct = sum(r["meta_1x2_correct"] for r in results)
    print(f"\n=== AGGREGATE META 1X2: {total_correct}/{total_n} = "
          f"{100 * total_correct / total_n:.2f}% ===")
    print("\nKarsilastirma:")
    print("  Joint argmax 1X2:    40.08%")
    print("  Expected rounded 1X2: 46.34%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
