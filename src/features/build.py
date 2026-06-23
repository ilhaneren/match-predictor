"""Mac bazli ozellik matrisi olusturur.

Her mac icin ozellikler, **yalnizca o macten onceki** maclara dayanir
(future-data leakage yok).

Kategoriler:
  * Form (son 5 ve 10 mac, herhangi ev/dep): gs, gc, h1_gs, h1_gc, h2_gs, h2_gc, puan
  * Venue-spesifik form (son 5 mac, evde EV / deplasmanda DEP)
  * Dinlenme gunu
  * Bahis orani turevleri (margin temizlenmis 1X2 olasiliklari)
  * Lig (one-hot)
  * Elo, pi-ratings, Berrar dynamic ratings
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.db.database import get_connection
from src.ingest.config import LEAGUES

FEATURE_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "features.csv"


def load_matches() -> pd.DataFrame:
    with get_connection() as conn:
        df = pd.read_sql(
            """
            SELECT id, league, season, match_date, home_team, away_team,
                   fthg, ftag, hthg, htag, ftr, htr,
                   b365h, b365d, b365a, b365ch, b365cd, b365ca,
                   psh, psd, psa, psch, pscd, psca,
                   maxh, maxd, maxa, avgh, avgd, avga,
                   bfeh, bfed, bfea,
                   b365_o25, b365_u25, b365_co25, b365_cu25,
                   ahh, b365_ahh, b365_aha,
                   ahch, b365_cahh, b365_caha,
                   hs, as_, hst, ast, hc, ac, hy, ay, hr, ar
            FROM matches
            WHERE fthg IS NOT NULL AND ftag IS NOT NULL
              AND hthg IS NOT NULL AND htag IS NOT NULL
            ORDER BY match_date, id
            """,
            conn,
        )
    df["match_date"] = pd.to_datetime(df["match_date"])
    # Bazi alt-seviye liglerde bahis sutunlari "-" veya "NR" string olabilir.
    # Sayisal kolonlari zorla cast et — uygunsuzlar NaN olur (XGBoost handle eder).
    for col in (
        "fthg", "ftag", "hthg", "htag",
        "b365h", "b365d", "b365a", "b365ch", "b365cd", "b365ca",
        "psh", "psd", "psa", "psch", "pscd", "psca",
        "maxh", "maxd", "maxa", "avgh", "avgd", "avga",
        "bfeh", "bfed", "bfea",
        "b365_o25", "b365_u25", "b365_co25", "b365_cu25",
        "ahh", "b365_ahh", "b365_aha",
        "ahch", "b365_cahh", "b365_caha",
        "hs", "as_", "hst", "ast", "hc", "ac",
        "hy", "ay", "hr", "ar",
    ):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _compute_opp_elo_per_event(df: pd.DataFrame) -> dict:
    """Her mac icin maç-oncesi her takimin rakibinin Elo'sunu hesapla.

    Donus: {match_id: (home_opp_elo, away_opp_elo)}
    - home_opp_elo = ev sahibinin rakibi (=deplasman) Elo'su
    - away_opp_elo = deplasmanin rakibi (=ev) Elo'su
    """
    elo_df, _, _ = compute_elo(df)
    # elo_df: id, home_elo, away_elo. Ama bu maç-oncesi snapshot.
    return {row["id"]: (row["away_elo"], row["home_elo"])
            for _, row in elo_df.iterrows()}


def build_event_log(df: pd.DataFrame) -> pd.DataFrame:
    """Her macten ev ve deplasman perspektifinden 2 satir uret.

    Her event'a rakibin maç-oncesi Elo'su eklenir — opponent-adjusted form icin.
    """
    # Maç-oncesi Elo (her takim icin rakibinin Elo'su)
    opp_elo_map = _compute_opp_elo_per_event(df)
    home_opp_elo = df["id"].map(lambda i: opp_elo_map.get(i, (1500.0, 1500.0))[0])
    away_opp_elo = df["id"].map(lambda i: opp_elo_map.get(i, (1500.0, 1500.0))[1])

    home = pd.DataFrame({
        "match_id": df["id"],
        "date": df["match_date"],
        "league": df["league"],
        "team": df["home_team"],
        "venue": "H",
        "opp_elo": home_opp_elo.values,
        "gs": df["fthg"],
        "gc": df["ftag"],
        "h1_gs": df["hthg"],
        "h1_gc": df["htag"],
        "h2_gs": df["fthg"] - df["hthg"],
        "h2_gc": df["ftag"] - df["htag"],
        "points": df["ftr"].map({"H": 3, "D": 1, "A": 0}),
        # Performans metrikleri (xG proxy)
        "shots": df.get("hs"),
        "shots_against": df.get("as_"),
        "shots_on_target": df.get("hst"),
        "sot_against": df.get("ast"),
        "corners": df.get("hc"),
        "corners_against": df.get("ac"),
        "cards": df.get("hy", 0).fillna(0) + 2 * df.get("hr", 0).fillna(0),
    })
    away = pd.DataFrame({
        "match_id": df["id"],
        "date": df["match_date"],
        "league": df["league"],
        "team": df["away_team"],
        "venue": "A",
        "opp_elo": away_opp_elo.values,
        "gs": df["ftag"],
        "gc": df["fthg"],
        "h1_gs": df["htag"],
        "h1_gc": df["hthg"],
        "h2_gs": df["ftag"] - df["htag"],
        "h2_gc": df["fthg"] - df["hthg"],
        "points": df["ftr"].map({"A": 3, "D": 1, "H": 0}),
        "shots": df.get("as_"),
        "shots_against": df.get("hs"),
        "shots_on_target": df.get("ast"),
        "sot_against": df.get("hst"),
        "corners": df.get("ac"),
        "corners_against": df.get("hc"),
        "cards": df.get("ay", 0).fillna(0) + 2 * df.get("ar", 0).fillna(0),
    })
    events = pd.concat([home, away], ignore_index=True)
    return events.sort_values(["team", "date", "match_id"]).reset_index(drop=True)


ROLL_COLS = ["gs", "gc", "h1_gs", "h1_gc", "h2_gs", "h2_gc", "points",
             "shots", "shots_against", "shots_on_target", "sot_against",
             "corners", "corners_against", "cards"]
VENUE_COLS = ["gs", "gc", "h1_gs", "h1_gc", "h2_gs", "h2_gc"]


def add_form(events: pd.DataFrame, windows: tuple[int, ...] = (5, 10)) -> pd.DataFrame:
    """Genel form (herhangi venue) — onceki w mac ortalamasi."""
    for w in windows:
        for col in ROLL_COLS:
            new_col = f"{col}_form{w}"
            events[new_col] = (
                events.groupby("team")[col]
                .transform(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
            )
    return events


def add_venue_form(events: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Venue-spesifik form: takimin EV maclarinin son 5'i (veya DEP'in)."""
    for col in VENUE_COLS:
        new_col = f"{col}_vform{window}"
        events[new_col] = (
            events.groupby(["team", "venue"])[col]
            .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
        )
    return events


def add_rest_days(events: pd.DataFrame) -> pd.DataFrame:
    events = events.sort_values(["team", "date"]).reset_index(drop=True)
    events["_last"] = events.groupby("team")["date"].shift(1)
    events["rest_days"] = (events["date"] - events["_last"]).dt.days.clip(upper=30)
    events = events.drop(columns=["_last"])
    return events


def pivot_to_matches(df: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    feature_cols = [
        c for c in events.columns
        if c.endswith(("form3", "form5", "form10", "vform5"))
        or c == "rest_days"
    ]
    home_ev = events[events["venue"] == "H"][["match_id"] + feature_cols].copy()
    home_ev.columns = ["match_id"] + [f"home_{c}" for c in feature_cols]

    away_ev = events[events["venue"] == "A"][["match_id"] + feature_cols].copy()
    away_ev.columns = ["match_id"] + [f"away_{c}" for c in feature_cols]

    out = df.merge(home_ev, left_on="id", right_on="match_id", how="left").drop(columns=["match_id"])
    out = out.merge(away_ev, left_on="id", right_on="match_id", how="left").drop(columns=["match_id"])
    return out


def compute_elo(
    df: pd.DataFrame,
    k: float = 20.0,
    hfa: float = 80.0,
    regression: float = 0.25,
    init_rating: float = 1500.0,
) -> tuple[pd.DataFrame, dict[str, float], dict[str, str]]:
    """Her mac icin maç-oncesi Elo snapshotu hesaplar (tarihe gore sirali).

    Standard sportif Elo + futbol-ozel gol-farki carpani + sezon basinda
    ortalamaya regresyon (transferler/terfi-kume dusme icin).

    Donus:
        (mac_basina_snapshot_df, son_takim_elo_dict, son_sezon_dict)
        son_takim_elo: tum maclardan sonra her takimin Elo'su
        son_sezon: her takimin son gorduğü sezon (yeni sezon icin regression)
    """
    df = df.sort_values(["match_date", "id"]).reset_index(drop=True)
    teams: dict[str, float] = {}
    last_season: dict[str, str] = {}
    out_rows = []

    for _, row in df.iterrows():
        h, a = row["home_team"], row["away_team"]
        s = row["season"]

        for team in (h, a):
            if team not in teams:
                teams[team] = init_rating
                last_season[team] = s
            elif last_season[team] != s:
                # Sezon degisikligi: ortalamaya cek (yeni transferler, terfi/dusme)
                teams[team] = (1 - regression) * teams[team] + regression * init_rating
                last_season[team] = s

        home_elo, away_elo = teams[h], teams[a]
        out_rows.append({
            "id": row["id"],
            "home_elo": home_elo,
            "away_elo": away_elo,
            "elo_diff": home_elo - away_elo,
        })

        # Sonucu hesapla
        hg, ag = row["fthg"], row["ftag"]
        if hg > ag:
            result = 1.0
        elif hg < ag:
            result = 0.0
        else:
            result = 0.5

        # Gol farki carpani (FIFA / World Football Elo)
        gd = abs(hg - ag)
        if gd <= 1:
            g_mult = 1.0
        elif gd == 2:
            g_mult = 1.5
        else:
            g_mult = (11.0 + gd) / 8.0

        # Beklenen sonuc
        exp_home = 1.0 / (1.0 + 10.0 ** ((away_elo - home_elo - hfa) / 400.0))
        delta = k * g_mult * (result - exp_home)
        teams[h] += delta
        teams[a] -= delta

    return pd.DataFrame(out_rows), dict(teams), dict(last_season)


def add_elo_features(features_df: pd.DataFrame, df_sorted: pd.DataFrame) -> pd.DataFrame:
    elo_df, _, _ = compute_elo(df_sorted)
    return features_df.merge(elo_df, on="id", how="left")


def compute_pi_ratings(
    df: pd.DataFrame,
    lambda_: float = 0.054,
    gamma_: float = 0.79,
    init: float = 0.0,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Pi-ratings (Constantinou & Fenton 2013).

    Her takim icin EV ve DEP icin ayri rating tutulur. Update sirasinda
    cross-update yapilir (ev'deki performans dep rating'i de etkiler).

    Donus: (mac_basina_snapshot_df, son_takim_rating_dict)
    """
    df = df.sort_values(["match_date", "id"]).reset_index(drop=True)
    ratings: dict[str, dict[str, float]] = {}
    out_rows = []

    for _, row in df.iterrows():
        h, a = row["home_team"], row["away_team"]
        for t in (h, a):
            if t not in ratings:
                ratings[t] = {"H": init, "A": init}

        r_hh = ratings[h]["H"]
        r_ha = ratings[h]["A"]
        r_ah = ratings[a]["H"]
        r_aa = ratings[a]["A"]

        # Beklenen gol farki (ev sahibi perspektifinden)
        predicted = r_hh - r_aa
        actual = float(row["fthg"]) - float(row["ftag"])
        error = actual - predicted

        # Mac oncesi snapshot (feature olarak kullanilir)
        out_rows.append({
            "id": row["id"],
            "pi_home_H": r_hh,
            "pi_home_A": r_ha,
            "pi_away_H": r_ah,
            "pi_away_A": r_aa,
            "pi_strength_h": (r_hh + r_ha) / 2.0,
            "pi_strength_a": (r_ah + r_aa) / 2.0,
            "pi_diff": r_hh - r_aa,
        })

        # Logaritmik yumuşatma (Constantinou psi-fonksiyonu)
        sign = 1.0 if error >= 0 else -1.0
        psi_e = sign * np.log10(1.0 + abs(error))

        # Update — ev sahibi
        ratings[h]["H"] += lambda_ * psi_e
        ratings[h]["A"] += gamma_ * lambda_ * psi_e
        # Update — deplasman (ters yönlü)
        ratings[a]["A"] -= lambda_ * psi_e
        ratings[a]["H"] -= gamma_ * lambda_ * psi_e

    return pd.DataFrame(out_rows), dict(ratings)


def add_pi_ratings(features_df: pd.DataFrame, df_sorted: pd.DataFrame) -> pd.DataFrame:
    pi_df, _ = compute_pi_ratings(df_sorted)
    return features_df.merge(pi_df, on="id", how="left")


def _load_berrar_hp() -> dict:
    """best_berrar.json varsa Optuna ile bulunan params'i yukle."""
    path = Path(__file__).resolve().parents[2] / "data" / "processed" / "best_berrar.json"
    if path.exists():
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def compute_berrar(
    df: pd.DataFrame,
    alpha: float | None = None,
    beta_h: float | None = None, beta_a: float | None = None,
    gamma_h: float | None = None, gamma_a: float | None = None,
    omega_oh: float | None = None, omega_dh: float | None = None,
    omega_oa: float | None = None, omega_da: float | None = None,
    init: float = 0.0,
) -> tuple[pd.DataFrame, dict[str, list[float]]]:
    """Berrar ratings (Berrar, Lopes & Dubitzky 2019).

    Her takim icin 4 rating: [home_off, home_def, away_off, away_def].
    Logistic fonksiyonla beklenen gol hesabi + gradient-style guncelleme.
    Soccer Prediction Challenge 2023'te exact score icin en iyi metot.

    None geçilen parametreler best_berrar.json'dan (Optuna sonucu) veya
    makale default'larindan yuklenir.

    Donus: (mac_basina_snapshot_df, son_takim_rating_dict)
    """
    hp = _load_berrar_hp()
    defaults = {"alpha": 5.0, "beta_h": 1.0, "beta_a": 1.0,
                "gamma_h": 0.1, "gamma_a": 0.1,
                "omega_oh": 0.2, "omega_dh": 0.2,
                "omega_oa": 0.2, "omega_da": 0.2}
    alpha    = alpha    if alpha    is not None else hp.get("alpha",    defaults["alpha"])
    beta_h   = beta_h   if beta_h   is not None else hp.get("beta_h",   defaults["beta_h"])
    beta_a   = beta_a   if beta_a   is not None else hp.get("beta_a",   defaults["beta_a"])
    gamma_h  = gamma_h  if gamma_h  is not None else hp.get("gamma_h",  defaults["gamma_h"])
    gamma_a  = gamma_a  if gamma_a  is not None else hp.get("gamma_a",  defaults["gamma_a"])
    omega_oh = omega_oh if omega_oh is not None else hp.get("omega_oh", defaults["omega_oh"])
    omega_dh = omega_dh if omega_dh is not None else hp.get("omega_dh", defaults["omega_dh"])
    omega_oa = omega_oa if omega_oa is not None else hp.get("omega_oa", defaults["omega_oa"])
    omega_da = omega_da if omega_da is not None else hp.get("omega_da", defaults["omega_da"])

    df = df.sort_values(["match_date", "id"]).reset_index(drop=True)
    ratings: dict[str, list[float]] = {}
    out_rows = []

    for _, row in df.iterrows():
        h, a = row["home_team"], row["away_team"]
        for t in (h, a):
            if t not in ratings:
                ratings[t] = [init, init, init, init]

        o_h, d_h = ratings[h][0], ratings[h][1]
        o_a, d_a = ratings[a][2], ratings[a][3]

        # Beklenen goller (logistic)
        g_h_hat = alpha / (1.0 + np.exp(-beta_h * (o_h + d_a) - gamma_h))
        g_a_hat = alpha / (1.0 + np.exp(-beta_a * (o_a + d_h) - gamma_a))

        out_rows.append({
            "id": row["id"],
            "berrar_home_off": o_h,
            "berrar_home_def": d_h,
            "berrar_away_off": o_a,
            "berrar_away_def": d_a,
            "berrar_exp_home_goals": g_h_hat,
            "berrar_exp_away_goals": g_a_hat,
            "berrar_exp_total": g_h_hat + g_a_hat,
            "berrar_exp_diff": g_h_hat - g_a_hat,
        })

        # Update (her maç sonrası rating'leri ayarla — gradient gibi)
        g_h_actual = float(row["fthg"])
        g_a_actual = float(row["ftag"])
        err_h = g_h_actual - g_h_hat
        err_a = g_a_actual - g_a_hat
        ratings[h][0] += omega_oh * err_h   # home_off
        ratings[h][1] += omega_dh * err_a   # home_def
        ratings[a][2] += omega_oa * err_a   # away_off
        ratings[a][3] += omega_da * err_h   # away_def

    return pd.DataFrame(out_rows), dict(ratings)


def add_berrar_features(features_df: pd.DataFrame, df_sorted: pd.DataFrame) -> pd.DataFrame:
    berrar_df, _ = compute_berrar(df_sorted)
    return features_df.merge(berrar_df, on="id", how="left")


def add_odds_and_league(out: pd.DataFrame) -> pd.DataFrame:
    # 1X2 margin temizlenmis olasiliklari (Bet365 acilis)
    s = 1.0 / out["b365h"] + 1.0 / out["b365d"] + 1.0 / out["b365a"]
    out["odds_p_home"] = (1.0 / out["b365h"]) / s
    out["odds_p_draw"] = (1.0 / out["b365d"]) / s
    out["odds_p_away"] = (1.0 / out["b365a"]) / s
    out["odds_margin"] = s - 1.0

    # Over/Under 2.5 — toplam gol beklentisi (cok guclu sinyal)
    s_ou = 1.0 / out["b365_o25"] + 1.0 / out["b365_u25"]
    out["odds_p_over25"] = (1.0 / out["b365_o25"]) / s_ou
    out["odds_p_under25"] = 1.0 - out["odds_p_over25"]

    # Asian Handicap — ev avantaji magnitude
    out["ah_line"] = out["ahh"]   # negatif = ev sahibi favori
    s_ah = 1.0 / out["b365_ahh"] + 1.0 / out["b365_aha"]
    out["odds_p_ah_home"] = (1.0 / out["b365_ahh"]) / s_ah

    # Kapanis vs acilis farkı (sharp money sinyali)
    s_c = 1.0 / out["b365ch"] + 1.0 / out["b365cd"] + 1.0 / out["b365ca"]
    out["odds_p_home_close"] = (1.0 / out["b365ch"]) / s_c
    out["odds_drift_home"] = out["odds_p_home_close"] - out["odds_p_home"]

    # Pinnacle 1X2 (en sharp bookmaker — margin ~%2)
    s_p = 1.0 / out["psh"] + 1.0 / out["psd"] + 1.0 / out["psa"]
    out["odds_p_home_pin"] = (1.0 / out["psh"]) / s_p
    out["odds_p_draw_pin"] = (1.0 / out["psd"]) / s_p
    out["odds_p_away_pin"] = (1.0 / out["psa"]) / s_p

    # Pinnacle kapanis
    s_pc = 1.0 / out["psch"] + 1.0 / out["pscd"] + 1.0 / out["psca"]
    out["odds_p_home_pin_close"] = (1.0 / out["psch"]) / s_pc
    out["odds_p_draw_pin_close"] = (1.0 / out["pscd"]) / s_pc
    out["odds_p_away_pin_close"] = (1.0 / out["psca"]) / s_pc

    # Konsensus (Bet365 + Pinnacle ortalama — bias azaltma)
    out["odds_p_home_consensus"] = (out["odds_p_home"] + out["odds_p_home_pin"]) / 2.0
    out["odds_p_draw_consensus"] = (out["odds_p_draw"] + out["odds_p_draw_pin"]) / 2.0
    out["odds_p_away_consensus"] = (out["odds_p_away"] + out["odds_p_away_pin"]) / 2.0

    # Bookmaker uzlasmazlik (disagreement signal — degerli)
    out["odds_p_home_disagree"] = out["odds_p_home"] - out["odds_p_home_pin"]
    out["odds_p_away_disagree"] = out["odds_p_away"] - out["odds_p_away_pin"]

    # Maksimum bookmaker oranlari (value bet icin altin sinyal)
    s_max = 1.0 / out["maxh"] + 1.0 / out["maxd"] + 1.0 / out["maxa"]
    out["odds_p_home_max"] = (1.0 / out["maxh"]) / s_max
    out["odds_p_away_max"] = (1.0 / out["maxa"]) / s_max
    out["odds_max_margin"] = s_max - 1.0   # cogu zaman 0'a yakin (en sharp)

    # Ortalama bookmaker oranlari (konsensus)
    s_avg = 1.0 / out["avgh"] + 1.0 / out["avgd"] + 1.0 / out["avga"]
    out["odds_p_home_avg"] = (1.0 / out["avgh"]) / s_avg
    out["odds_p_draw_avg"] = (1.0 / out["avgd"]) / s_avg
    out["odds_p_away_avg"] = (1.0 / out["avga"]) / s_avg

    # Betfair Exchange (sharp money — true probability'ye en yakin)
    s_bfe = 1.0 / out["bfeh"] + 1.0 / out["bfed"] + 1.0 / out["bfea"]
    out["odds_p_home_bfe"] = (1.0 / out["bfeh"]) / s_bfe
    out["odds_p_draw_bfe"] = (1.0 / out["bfed"]) / s_bfe
    out["odds_p_away_bfe"] = (1.0 / out["bfea"]) / s_bfe

    # Multi-bookmaker konsensus (Bet365 + Pinnacle + Avg ortalamasi — bias azaltma)
    out["odds_p_home_multi"] = (out["odds_p_home"] + out["odds_p_home_pin"]
                                + out["odds_p_home_avg"]) / 3.0
    out["odds_p_away_multi"] = (out["odds_p_away"] + out["odds_p_away_pin"]
                                + out["odds_p_away_avg"]) / 3.0

    # ========================================================
    # BOOKMAKER ERROR PATTERN FEATURES (sistematik bias yakala)
    # `odds_` prefix'i ile feature_columns'a otomatik dahil
    # ========================================================
    # 1. Buyuk favori durumlari (bookmaker sik yanilir)
    out["odds_strong_home_favorite"] = (out["odds_p_home"] > 0.65).astype(int)
    out["odds_strong_away_favorite"] = (out["odds_p_away"] > 0.50).astype(int)
    out["odds_huge_home_favorite"] = (out["odds_p_home"] > 0.75).astype(int)
    out["odds_huge_away_favorite"] = (out["odds_p_away"] > 0.60).astype(int)

    # 2. Bookmaker uzlasmazlik (sharp money sinyali — sakatlık/squad değişim)
    out["odds_disagree_home_magnitude"] = (out["odds_p_home"] - out["odds_p_home_pin"]).abs()
    out["odds_disagree_away_magnitude"] = (out["odds_p_away"] - out["odds_p_away_pin"]).abs()
    out["odds_bookmakers_disagree"] = (
        (out["odds_disagree_home_magnitude"] > 0.05) |
        (out["odds_disagree_away_magnitude"] > 0.05)
    ).astype(int)

    # 3. Acilis -> kapanis kayma (sharp money)
    out["odds_significant_drift"] = (out["odds_drift_home"].abs() > 0.03).astype(int)
    out["odds_drift_magnitude"] = out["odds_drift_home"].abs()

    # 4. Beraberlik nadir bookmaker'a gore (sistematik bias)
    out["odds_draw_underprice"] = (out["odds_p_draw"] < 0.22).astype(int)
    out["odds_draw_overprice"] = (out["odds_p_draw"] > 0.30).astype(int)

    # 5. Yuksek margin (bookmaker belirsiz - sezon basi / kucuk lig)
    out["odds_uncertain_market"] = (out["odds_margin"] > 0.07).astype(int)

    # 6. Skoru tahmin etmek ne kadar zor: olasilik entropisi
    # Yuksek entropi = belirsiz mac, dusuk = kesin favori
    eps = 1e-10
    ph, pd_, pa = out["odds_p_home"], out["odds_p_draw"], out["odds_p_away"]
    out["odds_entropy"] = -(ph * np.log(ph + eps) + pd_ * np.log(pd_ + eps) + pa * np.log(pa + eps))

    # 7. Top 1X2'nin agirligi (favori ne kadar baskin?)
    out["odds_top_prob"] = pd.concat([ph, pd_, pa], axis=1).max(axis=1)
    out["odds_blowout_likely"] = (out["odds_top_prob"] > 0.70).astype(int)

    # 8. Over/Under ile 1X2 kombosu: yuksek skor + favori (taraf zaman izin verecek)
    if "odds_p_over25" in out.columns:
        out["odds_high_scoring_favorite"] = (
            (out["odds_top_prob"] > 0.55) & (out["odds_p_over25"] > 0.55)
        ).astype(int)

    # Lig one-hot (mevcut)

    # Lig one-hot
    for lig in LEAGUES:
        out[f"league_{lig}"] = (out["league"] == lig).astype(int)

    return out


def main() -> int:
    df = load_matches()
    print(f"Yuklenen mac: {len(df)}")

    events = build_event_log(df)
    print(f"Olay log: {len(events)} satir")

    events = add_form(events, windows=(3, 5, 10))
    events = add_venue_form(events, window=5)
    events = add_rest_days(events)
    print("Form (3/5/10) + venue + rest_days hesaplandi")

    features = pivot_to_matches(df, events)
    features = add_odds_and_league(features)
    features = add_elo_features(features, df)
    features = add_pi_ratings(features, df)
    features = add_berrar_features(features, df)
    from src.features.standings import add_standings_features
    features = add_standings_features(features, df)
    print("Elo + pi-ratings + Berrar ratings + standings eklendi")

    # Inf temizleme: eski sezonlarda eksik bahis oranlari 1/0 uretebilir
    features = features.replace([np.inf, -np.inf], np.nan)

    feature_cols = [c for c in features.columns
                    if c.startswith(("home_", "away_", "odds_", "league_",
                                      "elo_", "pi_", "berrar_"))]
    print(f"\nOzellik sayisi: {len(feature_cols)}")
    print(f"Toplam mac: {len(features)}")
    nan_per_col = features[feature_cols].isna().sum()
    high_nan = nan_per_col[nan_per_col > 100].sort_values(ascending=False)
    if len(high_nan):
        print(f"100'den fazla NaN olan ilk 5 sutun:")
        print(high_nan.head(5).to_string())

    FEATURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(FEATURE_PATH, index=False)
    print(f"\nKaydedildi: {FEATURE_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
