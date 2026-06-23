"""Lig sıralaması (standings) feature engineering.

Her mac icin **maç-oncesi** sıralama snapshot'i:
  - Position (sira), points, GD, gol oranlari
  - Relative position (0=en ust, 1=en alt) — lig boyutundan bagimsiz
  - Title race (top 4) / relegation zone (bottom 3) gostergeleri
  - Position difference (ev - dep) — kalite farki

Veri dogru icin: sezon basinda 0 puan, her mac sonrasi guncellenir.
Iki takim arasi maç-oncesi tablo durumu kaydedilir.
"""
from __future__ import annotations

import pandas as pd


def compute_standings_features(df: pd.DataFrame) -> pd.DataFrame:
    """Her mac icin maç-oncesi sıralama feature'lari hesapla.

    df: DB'den okunmus matches DataFrame. Sutunlar: id, league, season,
    match_date, home_team, away_team, fthg, ftag.

    Donus: id sütunu ile birlikte standings feature'lari.
    """
    df_sorted = df.sort_values(["season", "league", "match_date", "id"]).reset_index(drop=True)
    standings: dict[tuple[str, str], dict[str, dict]] = {}
    output = []

    for _, row in df_sorted.iterrows():
        season = row["season"]
        league = row["league"]
        key = (season, league)
        if key not in standings:
            standings[key] = {}
        ls = standings[key]
        home = row["home_team"]
        away = row["away_team"]

        for team in (home, away):
            if team not in ls:
                ls[team] = {"points": 0, "gf": 0, "ga": 0, "played": 0}

        # Sıralama: puana göre, sonra GD, sonra atılan gol
        sorted_teams = sorted(
            ls.items(),
            key=lambda x: (-x[1]["points"], -(x[1]["gf"] - x[1]["ga"]), -x[1]["gf"]),
        )
        n_teams = len(ls)
        pos_map = {t: rank for rank, (t, _) in enumerate(sorted_teams, 1)}

        home_pos = pos_map.get(home, n_teams)
        away_pos = pos_map.get(away, n_teams)
        home_stats = ls[home]
        away_stats = ls[away]

        # Relative position (0=en ust, 1=en alt)
        denom = max(n_teams - 1, 1)
        home_pos_rel = (home_pos - 1) / denom
        away_pos_rel = (away_pos - 1) / denom

        # Lig tipik mac sayisi (38, 34, 30) — kalan tahminleri icin
        # Played > 0 olunca tablo kuruluyor, sezon ortasinda ozellikle anlamli
        played = home_stats["played"]
        # Sezonun yaklasik ilerlemesi (tipik 30-38 mac arasi)
        season_progress = min(played / 30.0, 1.0) if played > 0 else 0.0

        output.append({
            "id": row["id"],
            # Pozisyon
            "home_position": home_pos,
            "away_position": away_pos,
            "position_diff": home_pos - away_pos,  # negatif = ev daha iyi
            "home_pos_rel": home_pos_rel,
            "away_pos_rel": away_pos_rel,
            "pos_rel_diff": home_pos_rel - away_pos_rel,
            # Puan
            "home_points": home_stats["points"],
            "away_points": away_stats["points"],
            "points_diff": home_stats["points"] - away_stats["points"],
            # Form: puan/mac
            "home_ppg": home_stats["points"] / max(home_stats["played"], 1),
            "away_ppg": away_stats["points"] / max(away_stats["played"], 1),
            # Gol farki
            "home_gd": home_stats["gf"] - home_stats["ga"],
            "away_gd": away_stats["gf"] - away_stats["ga"],
            # Sampiyonluk / kume durumu (relative)
            "home_in_top4": int(home_pos_rel <= 0.20),
            "away_in_top4": int(away_pos_rel <= 0.20),
            "home_in_relegation": int(home_pos_rel >= 0.80),
            "away_in_relegation": int(away_pos_rel >= 0.80),
            # Maç oynama sayisi (sezon ilerlemesi)
            "home_played": home_stats["played"],
            "away_played": away_stats["played"],
            "season_progress": season_progress,
            # Motivasyon farkları
            # Sampiyonluk yarisi (ev top4 + dep top4): yuksek tempo
            "both_in_top4": int(home_pos_rel <= 0.20 and away_pos_rel <= 0.20),
            # Kume yarisi (ev relegation + dep relegation): sert oyun
            "both_in_relegation": int(home_pos_rel >= 0.80 and away_pos_rel >= 0.80),
            # Asimetrik motivasyon (biri sampiyonluk yarisi, digeri orta sira) — favori daha agresif
            "mismatch_top_mid": int(
                (home_pos_rel <= 0.20 and 0.20 < away_pos_rel < 0.80)
                or (away_pos_rel <= 0.20 and 0.20 < home_pos_rel < 0.80)
            ),
        })

        # Maç sonucunu standings'e isle (eger oynanmissa)
        hg = row.get("fthg")
        ag = row.get("ftag")
        if pd.isna(hg) or pd.isna(ag):
            continue
        hg, ag = int(hg), int(ag)
        home_stats["gf"] += hg
        home_stats["ga"] += ag
        home_stats["played"] += 1
        away_stats["gf"] += ag
        away_stats["ga"] += hg
        away_stats["played"] += 1
        if hg > ag:
            home_stats["points"] += 3
        elif hg < ag:
            away_stats["points"] += 3
        else:
            home_stats["points"] += 1
            away_stats["points"] += 1

    return pd.DataFrame(output)


def add_standings_features(features_df: pd.DataFrame, df_sorted: pd.DataFrame) -> pd.DataFrame:
    """Features matrix'ine standings feature'larini ekle."""
    standings_df = compute_standings_features(df_sorted)
    return features_df.merge(standings_df, on="id", how="left")


def get_current_standings(df: pd.DataFrame) -> dict:
    """Tum maclar islendikten sonra (season, league) -> {team: stats}.

    Yaklasan maclar icin lookup: takimin o sezondaki guncel sira/puan/GD.
    """
    df_sorted = df.sort_values(["season", "league", "match_date", "id"]).reset_index(drop=True)
    standings = {}

    for _, row in df_sorted.iterrows():
        hg = row.get("fthg")
        ag = row.get("ftag")
        if pd.isna(hg) or pd.isna(ag):
            continue
        key = (row["season"], row["league"])
        if key not in standings:
            standings[key] = {}
        ls = standings[key]
        home, away = row["home_team"], row["away_team"]
        for team in (home, away):
            if team not in ls:
                ls[team] = {"points": 0, "gf": 0, "ga": 0, "played": 0}
        hg, ag = int(hg), int(ag)
        ls[home]["gf"] += hg
        ls[home]["ga"] += ag
        ls[home]["played"] += 1
        ls[away]["gf"] += ag
        ls[away]["ga"] += hg
        ls[away]["played"] += 1
        if hg > ag:
            ls[home]["points"] += 3
        elif hg < ag:
            ls[away]["points"] += 3
        else:
            ls[home]["points"] += 1
            ls[away]["points"] += 1
    return standings


def standings_features_for_match(standings_dict: dict, season: str, league: str,
                                   home_team: str, away_team: str) -> dict:
    """Tek bir yaklasan mac icin standings feature'larini hesapla.

    standings_dict: get_current_standings ciktisi.
    """
    ls = standings_dict.get((season, league), {})
    n_teams = max(len(ls), 1)
    denom = max(n_teams - 1, 1)

    sorted_teams = sorted(
        ls.items(),
        key=lambda x: (-x[1]["points"], -(x[1]["gf"] - x[1]["ga"]), -x[1]["gf"]),
    )
    pos_map = {t: rank for rank, (t, _) in enumerate(sorted_teams, 1)}

    h_stats = ls.get(home_team, {"points": 0, "gf": 0, "ga": 0, "played": 0})
    a_stats = ls.get(away_team, {"points": 0, "gf": 0, "ga": 0, "played": 0})
    h_pos = pos_map.get(home_team, n_teams)
    a_pos = pos_map.get(away_team, n_teams)
    h_pos_rel = (h_pos - 1) / denom
    a_pos_rel = (a_pos - 1) / denom
    played_avg = (h_stats["played"] + a_stats["played"]) / 2.0
    season_progress = min(played_avg / 30.0, 1.0)

    return {
        "home_position": h_pos,
        "away_position": a_pos,
        "position_diff": h_pos - a_pos,
        "home_pos_rel": h_pos_rel,
        "away_pos_rel": a_pos_rel,
        "pos_rel_diff": h_pos_rel - a_pos_rel,
        "home_points": h_stats["points"],
        "away_points": a_stats["points"],
        "points_diff": h_stats["points"] - a_stats["points"],
        "home_ppg": h_stats["points"] / max(h_stats["played"], 1),
        "away_ppg": a_stats["points"] / max(a_stats["played"], 1),
        "home_gd": h_stats["gf"] - h_stats["ga"],
        "away_gd": a_stats["gf"] - a_stats["ga"],
        "home_in_top4": int(h_pos_rel <= 0.20),
        "away_in_top4": int(a_pos_rel <= 0.20),
        "home_in_relegation": int(h_pos_rel >= 0.80),
        "away_in_relegation": int(a_pos_rel >= 0.80),
        "home_played": h_stats["played"],
        "away_played": a_stats["played"],
        "season_progress": season_progress,
        "both_in_top4": int(h_pos_rel <= 0.20 and a_pos_rel <= 0.20),
        "both_in_relegation": int(h_pos_rel >= 0.80 and a_pos_rel >= 0.80),
        "mismatch_top_mid": int(
            (h_pos_rel <= 0.20 and 0.20 < a_pos_rel < 0.80)
            or (a_pos_rel <= 0.20 and 0.20 < h_pos_rel < 0.80)
        ),
    }
