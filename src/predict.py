"""Tahmin CLI.

Iki mod:
  1. YAKLASAN: football-data.co.uk fixtures.csv'den gelecek maclari ceker,
     tahmin uretir, tablo gosterir.
  2. DEMO (fallback): Yaklasan mac yoksa, son N oynanmis maci alir ve
     tahmin vs gercek karsilastirmasi yapar.
"""
from __future__ import annotations

import pickle
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from src.db.database import get_connection
from src.features.build import (
    add_form,
    add_odds_and_league,
    add_rest_days,
    add_venue_form,
    build_event_log,
    compute_berrar,
    compute_elo,
    compute_pi_ratings,
    load_matches,
)
from src.features.standings import get_current_standings, standings_features_for_match
from src.ingest.fixtures import fetch_fixtures_csv, parse_fixtures
from src.models.meta_stacking import build_meta_features
from src.models.xgb_backtest import (
    expected_optimized, expected_rounded, joint_predict, joint_predict_consistent, top_k_joint,
)
from src.models.xgb_train import MODEL_PATH, TARGETS

# Yeni: PyTorch NN model (opsiyonel)
try:
    from src.models.nn_torch import MODEL_PATH as NN_MODEL_PATH, predict_torch
except Exception:
    NN_MODEL_PATH = None
    predict_torch = None

DEMO_LAST_N = 15


def build_upcoming_features(fixtures: pd.DataFrame, events: pd.DataFrame,
                            history_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Yaklasan her mac icin features satiri uret. Form son event'tan, Elo gecmis tum maclardan."""
    general_cols = [c for c in events.columns if c.endswith(("form3", "form5", "form10"))]
    venue_cols = [c for c in events.columns if c.endswith("vform5")]

    last = events.sort_values("date").groupby("team").tail(1).set_index("team")
    last_home = events[events["venue"] == "H"].sort_values("date").groupby("team").tail(1).set_index("team")
    last_away = events[events["venue"] == "A"].sort_values("date").groupby("team").tail(1).set_index("team")

    rows = []
    for _, fix in fixtures.iterrows():
        row: dict = fix.to_dict()

        # Ev sahibi - genel form
        if fix["home_team"] in last.index:
            le = last.loc[fix["home_team"]]
            for c in general_cols:
                row[f"home_{c}"] = le[c]
            row["home_rest_days"] = (pd.Timestamp(fix["match_date"]) - le["date"]).days
        else:
            for c in general_cols:
                row[f"home_{c}"] = np.nan
            row["home_rest_days"] = np.nan

        # Ev sahibi - venue (H) form
        if fix["home_team"] in last_home.index:
            le = last_home.loc[fix["home_team"]]
            for c in venue_cols:
                row[f"home_{c}"] = le[c]
        else:
            for c in venue_cols:
                row[f"home_{c}"] = np.nan

        # Deplasman - genel form
        if fix["away_team"] in last.index:
            le = last.loc[fix["away_team"]]
            for c in general_cols:
                row[f"away_{c}"] = le[c]
            row["away_rest_days"] = (pd.Timestamp(fix["match_date"]) - le["date"]).days
        else:
            for c in general_cols:
                row[f"away_{c}"] = np.nan
            row["away_rest_days"] = np.nan

        # Deplasman - venue (A) form
        if fix["away_team"] in last_away.index:
            le = last_away.loc[fix["away_team"]]
            for c in venue_cols:
                row[f"away_{c}"] = le[c]
        else:
            for c in venue_cols:
                row[f"away_{c}"] = np.nan

        rows.append(row)

    df = pd.DataFrame(rows)
    df = add_odds_and_league(df)

    # Elo + Pi-ratings: gecmis tum maclardan turetilen takim rating'leri
    if history_df is not None and len(history_df) > 0:
        _, current_elos, _ = compute_elo(history_df)
        df["home_elo"] = df["home_team"].map(current_elos).fillna(1500.0)
        df["away_elo"] = df["away_team"].map(current_elos).fillna(1500.0)
        df["elo_diff"] = df["home_elo"] - df["away_elo"]

        _, pi_ratings = compute_pi_ratings(history_df)
        df["pi_home_H"] = df["home_team"].map(lambda t: pi_ratings.get(t, {}).get("H", 0.0))
        df["pi_home_A"] = df["home_team"].map(lambda t: pi_ratings.get(t, {}).get("A", 0.0))
        df["pi_away_H"] = df["away_team"].map(lambda t: pi_ratings.get(t, {}).get("H", 0.0))
        df["pi_away_A"] = df["away_team"].map(lambda t: pi_ratings.get(t, {}).get("A", 0.0))
        df["pi_strength_h"] = (df["pi_home_H"] + df["pi_home_A"]) / 2.0
        df["pi_strength_a"] = (df["pi_away_H"] + df["pi_away_A"]) / 2.0
        df["pi_diff"] = df["pi_home_H"] - df["pi_away_A"]

        # Berrar ratings + logistic expected goals
        _, berrar = compute_berrar(history_df)
        alpha, beta, gamma = 5.0, 1.0, 0.1
        df["berrar_home_off"] = df["home_team"].map(lambda t: berrar.get(t, [0]*4)[0])
        df["berrar_home_def"] = df["home_team"].map(lambda t: berrar.get(t, [0]*4)[1])
        df["berrar_away_off"] = df["away_team"].map(lambda t: berrar.get(t, [0]*4)[2])
        df["berrar_away_def"] = df["away_team"].map(lambda t: berrar.get(t, [0]*4)[3])
        df["berrar_exp_home_goals"] = alpha / (1 + np.exp(
            -beta * (df["berrar_home_off"] + df["berrar_away_def"]) - gamma))
        df["berrar_exp_away_goals"] = alpha / (1 + np.exp(
            -beta * (df["berrar_away_off"] + df["berrar_home_def"]) - gamma))
        df["berrar_exp_total"] = df["berrar_exp_home_goals"] + df["berrar_exp_away_goals"]
        df["berrar_exp_diff"] = df["berrar_exp_home_goals"] - df["berrar_exp_away_goals"]
    else:
        for col in ("home_elo", "away_elo"):
            df[col] = 1500.0
        df["elo_diff"] = 0.0
        for col in ("pi_home_H", "pi_home_A", "pi_away_H", "pi_away_A",
                    "pi_strength_h", "pi_strength_a", "pi_diff",
                    "berrar_home_off", "berrar_home_def",
                    "berrar_away_off", "berrar_away_def",
                    "berrar_exp_home_goals", "berrar_exp_away_goals",
                    "berrar_exp_total", "berrar_exp_diff"):
            df[col] = 0.0

    # Standings features (lig sıralaması) — fragment-free yontemi
    if history_df is not None and len(history_df) > 0:
        current_season = history_df["season"].max()
        stand = get_current_standings(history_df)
        standings_rows = []
        for _, row in df.iterrows():
            standings_rows.append(standings_features_for_match(
                stand, current_season, row["league"], row["home_team"], row["away_team"]
            ))
        # Tum sutunlari float'a zorla — int64/float64 dtype catismasini onler
        standings_df = pd.DataFrame(standings_rows).astype(float)
        df = pd.concat([df.reset_index(drop=True), standings_df.reset_index(drop=True)], axis=1)

    return df


PREDICT_METHODS = {
    "Expected Optimized (yeni default)": expected_optimized,
    "Joint argmax": joint_predict,
    "Expected rounded (round)": expected_rounded,
}


def predict_batch(features_df: pd.DataFrame, models: dict, feat_cols: list[str],
                  method: str = "Joint argmax", include_top_k: bool = False, k: int = 3,
                  meta_model=None, meta_scaler=None,
                  nn_bundle=None):
    """Tahmin uretir. method ile yontem secilir, include_top_k ile alternatifler de eklenir.
    meta_model + meta_scaler verilirse meta-stacking 1X2 olasiliklari da eklenir."""
    X = features_df.reindex(columns=feat_cols)
    raw = {t: models[t].predict(X) for t in TARGETS}
    # Ek pazar tahminleri (varsa)
    extras = {}
    for tgt in ("total_corners", "total_cards"):
        if tgt in models:
            extras[tgt] = models[tgt].predict(X)

    # Meta-stacking 1X2 olasilik tahminleri (XGB lambda + odds -> LR)
    meta_probs = None
    if meta_model is not None and meta_scaler is not None:
        meta_X = build_meta_features(features_df.reset_index(drop=True), raw)
        meta_X_scaled = meta_scaler.transform(meta_X)
        meta_probs_arr = meta_model.predict_proba(meta_X_scaled)
        classes = list(meta_model.classes_)
        meta_probs = {
            "p_home": meta_probs_arr[:, classes.index("H")] if "H" in classes else None,
            "p_draw": meta_probs_arr[:, classes.index("D")] if "D" in classes else None,
            "p_away": meta_probs_arr[:, classes.index("A")] if "A" in classes else None,
        }

    # NN-based meta 1X2 (walking-forward: %51.66 — XGB meta'dan +2.08pp)
    nn_meta_probs = None
    if nn_bundle is not None and predict_torch is not None and "nn_meta_1x2" in nn_bundle:
        nn_raw = predict_torch(nn_bundle, features_df)
        nn_meta_X = build_meta_features(features_df.reset_index(drop=True), nn_raw)
        nn_scaler = nn_bundle["nn_meta_scaler"]
        nn_meta = nn_bundle["nn_meta_1x2"]
        nn_meta_X_scaled = nn_scaler.transform(nn_meta_X)
        nn_meta_probs_arr = nn_meta.predict_proba(nn_meta_X_scaled)
        nn_classes = list(nn_meta.classes_)
        nn_meta_probs = {
            "p_home": nn_meta_probs_arr[:, nn_classes.index("H")] if "H" in nn_classes else None,
            "p_draw": nn_meta_probs_arr[:, nn_classes.index("D")] if "D" in nn_classes else None,
            "p_away": nn_meta_probs_arr[:, nn_classes.index("A")] if "A" in nn_classes else None,
        }

    fn = PREDICT_METHODS.get(method, joint_predict)
    results = []
    for i in range(len(features_df)):
        lams = (raw["h1_h"][i], raw["h1_a"][i], raw["h2_h"][i], raw["h2_a"][i])
        iy_h, iy_a, ms_h, ms_a = fn(*lams)
        entry = {
            "iy_h": iy_h, "iy_a": iy_a, "ms_h": ms_h, "ms_a": ms_a,
            "lam_h1_h": float(lams[0]), "lam_h1_a": float(lams[1]),
            "lam_h2_h": float(lams[2]), "lam_h2_a": float(lams[3]),
            "lam_ms_h": float(lams[0] + lams[2]),
            "lam_ms_a": float(lams[1] + lams[3]),
        }
        for tgt, arr in extras.items():
            entry[f"lam_{tgt}"] = float(arr[i])
        if meta_probs is not None:
            entry["meta_p_home"] = float(meta_probs["p_home"][i])
            entry["meta_p_draw"] = float(meta_probs["p_draw"][i])
            entry["meta_p_away"] = float(meta_probs["p_away"][i])
            triplet = [meta_probs["p_home"][i], meta_probs["p_draw"][i], meta_probs["p_away"][i]]
            entry["meta_1x2"] = ["H", "D", "A"][int(np.argmax(triplet))]
        if nn_meta_probs is not None:
            entry["nn_meta_p_home"] = float(nn_meta_probs["p_home"][i])
            entry["nn_meta_p_draw"] = float(nn_meta_probs["p_draw"][i])
            entry["nn_meta_p_away"] = float(nn_meta_probs["p_away"][i])
            t2 = [nn_meta_probs["p_home"][i], nn_meta_probs["p_draw"][i], nn_meta_probs["p_away"][i]]
            best_outcome = ["H", "D", "A"][int(np.argmax(t2))]
            entry["nn_meta_1x2"] = best_outcome

            # NN meta 1X2 outcome ile uyumlu skor
            ciy_h, ciy_a, cms_h, cms_a = joint_predict_consistent(*lams, outcome=best_outcome)
            entry["consistent_iy_h"] = ciy_h
            entry["consistent_iy_a"] = ciy_a
            entry["consistent_ms_h"] = cms_h
            entry["consistent_ms_a"] = cms_a
        if include_top_k:
            entry["top_k"] = top_k_joint(*lams, k=k)
        results.append(entry)
    return results


def show_upcoming_table(fixtures_with_features: pd.DataFrame, predictions: list) -> None:
    print()
    print("=" * 95)
    print("  YAKLASAN MAC TAHMINLERI")
    print("=" * 95)
    print(f"  {'Tarih':<11} {'Lig':<4} {'Ev sahibi':<20} {'Deplasman':<20} {'IY':<6} {'MS':<6}  Piyasa H/D/A")
    print("  " + "-" * 91)
    for i, row in fixtures_with_features.iterrows():
        p = predictions[i]
        date_str = pd.Timestamp(row["match_date"]).strftime("%Y-%m-%d")
        ph = row["odds_p_home"] * 100 if not pd.isna(row["odds_p_home"]) else 0
        pd_ = row["odds_p_draw"] * 100 if not pd.isna(row["odds_p_draw"]) else 0
        pa = row["odds_p_away"] * 100 if not pd.isna(row["odds_p_away"]) else 0
        print(f"  {date_str:<11} {row['league']:<4} {str(row['home_team'])[:20]:<20} "
              f"{str(row['away_team'])[:20]:<20} {p['iy_h']}-{p['iy_a']:<4} {p['ms_h']}-{p['ms_a']:<4}  "
              f"H{ph:>2.0f}% D{pd_:>2.0f}% A{pa:>2.0f}%")
    print("=" * 95)


def show_demo_table(df: pd.DataFrame, predictions: list) -> None:
    print()
    print("=" * 105)
    print(f"  DEMO: SON {len(df)} OYNANMIS MACTA TAHMIN vs GERCEK")
    print("=" * 105)
    print(f"  {'Tarih':<11} {'Lig':<4} {'Mac':<42} {'Tahmin IY-MS':<14} {'Gercek IY-MS':<14}  IY  MS")
    print("  " + "-" * 101)
    iy_correct = 0
    ms_correct = 0
    both_correct = 0
    for i, row in df.reset_index(drop=True).iterrows():
        p = predictions[i]
        iy_h, iy_a, ms_h, ms_a = p["iy_h"], p["iy_a"], p["ms_h"], p["ms_a"]
        act_iy_h, act_iy_a = int(row["hthg"]), int(row["htag"])
        act_ms_h, act_ms_a = int(row["fthg"]), int(row["ftag"])
        date_str = pd.Timestamp(row["match_date"]).strftime("%Y-%m-%d")
        mac = f"{str(row['home_team'])[:18]} vs {str(row['away_team'])[:18]}"
        tahmin = f"IY {iy_h}-{iy_a} MS {ms_h}-{ms_a}"
        gercek = f"IY {act_iy_h}-{act_iy_a} MS {act_ms_h}-{act_ms_a}"
        iy_ok = (iy_h, iy_a) == (act_iy_h, act_iy_a)
        ms_ok = (ms_h, ms_a) == (act_ms_h, act_ms_a)
        iy_correct += iy_ok
        ms_correct += ms_ok
        if iy_ok and ms_ok:
            both_correct += 1
        print(f"  {date_str:<11} {row['league']:<4} {mac:<42} {tahmin:<14} {gercek:<14}  "
              f"{'OK' if iy_ok else '.':<3} {'OK' if ms_ok else '.':<3}")
    print("=" * 105)
    n = len(df)
    print(f"  Ozet: IY {iy_correct}/{n} ({100*iy_correct/n:.0f}%) | "
          f"MS {ms_correct}/{n} ({100*ms_correct/n:.0f}%) | "
          f"Her ikisi {both_correct}/{n} ({100*both_correct/n:.0f}%)")


def run_demo_mode(models: dict, feat_cols: list[str]) -> None:
    """Son DEMO_LAST_N oynanmis maci alir, tahmin + gercek karsilastirmasi."""
    print(f"\n(Yaklasan mac yok — son {DEMO_LAST_N} oynanmis macta demo modu)\n")
    from src.features.build import FEATURE_PATH
    df = pd.read_csv(FEATURE_PATH)
    df["match_date"] = pd.to_datetime(df["match_date"])
    df = df.sort_values("match_date").tail(DEMO_LAST_N).reset_index(drop=True)
    preds = predict_batch(df, models, feat_cols)
    show_demo_table(df, preds)


def run_upcoming_mode(models: dict, feat_cols: list[str], fixtures: pd.DataFrame) -> None:
    print(f"\n{len(fixtures)} yaklasan mac bulundu.")
    print("Form ozellikleri gecmis veriden hesaplaniyor...")
    history = load_matches()
    events = build_event_log(history)
    events = add_form(events, windows=(3, 5, 10))
    events = add_venue_form(events, window=5)
    events = add_rest_days(events)

    feats = build_upcoming_features(fixtures, events, history_df=history)
    preds = predict_batch(feats, models, feat_cols)
    show_upcoming_table(feats, preds)


def main() -> int:
    if not MODEL_PATH.exists():
        print("Model bulunamadi. Once: python -m src.refresh")
        return 1

    with open(MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)
    models = bundle["models"]
    feat_cols = bundle["feature_cols"]

    print("Yaklasan maclar fixtures.csv'den cekiliyor...")
    try:
        raw = fetch_fixtures_csv()
        fixtures = parse_fixtures(raw, only_future=True)
    except Exception as e:
        print(f"Fixtures cekilemedi: {e}")
        fixtures = pd.DataFrame()

    if len(fixtures) > 0:
        run_upcoming_mode(models, feat_cols, fixtures)
    else:
        run_demo_mode(models, feat_cols)

    return 0


if __name__ == "__main__":
    sys.exit(main())
