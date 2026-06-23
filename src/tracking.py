"""Tahmin log sistemi — production tracking.

Yaklasan maclar icin yapilan tahminler JSONL log'a kaydedilir.
Sonradan DB'deki gercek sonuclarla join edilerek performans olculur.

Bu sayede model degisse bile **gecmis tahminler korunur** —
'O tarihte ne dedik, gercek ne oldu?' sorusu cevaplanabilir.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

LOG_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "predictions_log.jsonl"


def make_match_key(league: str, match_date, home_team: str, away_team: str) -> str:
    """Unique mac kimligi (duplicate log onler)."""
    date_str = pd.Timestamp(match_date).strftime("%Y-%m-%d")
    return f"{date_str}|{league}|{home_team}|{away_team}"


def log_predictions(fixtures_df: pd.DataFrame, preds: list[dict]) -> int:
    """Yaklasan maclar icin tahminleri JSONL log'a yaz.

    Duplicate (ayni mac, ayni model timestamp) onlenmez — kullanici her hafta
    tahmin yapinca log buyur. Analiz sirasinda match_key + son tahmin alinir.

    Donus: yazilan satir sayisi.
    """
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().isoformat(timespec="seconds")
    written = 0
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        for i, row in fixtures_df.reset_index(drop=True).iterrows():
            p = preds[i]
            entry = {
                "predicted_at": timestamp,
                "match_key": make_match_key(row["league"], row["match_date"],
                                              row["home_team"], row["away_team"]),
                "match_date": pd.Timestamp(row["match_date"]).strftime("%Y-%m-%d"),
                "league": row["league"],
                "home_team": row["home_team"],
                "away_team": row["away_team"],
                # Tahminler
                "iy_pred": [int(p.get("consistent_iy_h", p["iy_h"])),
                             int(p.get("consistent_iy_a", p["iy_a"]))],
                "ms_pred": [int(p.get("consistent_ms_h", p["ms_h"])),
                             int(p.get("consistent_ms_a", p["ms_a"]))],
                "argmax_iy": [int(p["iy_h"]), int(p["iy_a"])],
                "argmax_ms": [int(p["ms_h"]), int(p["ms_a"])],
                "nn_meta_1x2": p.get("nn_meta_1x2"),
                "nn_meta_probs": {
                    "H": p.get("nn_meta_p_home"),
                    "D": p.get("nn_meta_p_draw"),
                    "A": p.get("nn_meta_p_away"),
                },
                "lambdas": {
                    "h1_h": p["lam_h1_h"], "h1_a": p["lam_h1_a"],
                    "h2_h": p["lam_h2_h"], "h2_a": p["lam_h2_a"],
                },
                # Bookmaker (Bet365 acilis)
                "bookmaker_probs": {
                    "H": float(row["odds_p_home"]) if not pd.isna(row.get("odds_p_home", float("nan"))) else None,
                    "D": float(row["odds_p_draw"]) if not pd.isna(row.get("odds_p_draw", float("nan"))) else None,
                    "A": float(row["odds_p_away"]) if not pd.isna(row.get("odds_p_away", float("nan"))) else None,
                },
            }
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            written += 1
    return written


def load_predictions_log() -> pd.DataFrame:
    """Log dosyasini DataFrame olarak yukle."""
    if not LOG_PATH.exists():
        return pd.DataFrame()
    rows = []
    with open(LOG_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return pd.DataFrame(rows)


def get_latest_predictions_per_match(log_df: pd.DataFrame) -> pd.DataFrame:
    """Her mac icin SON tahmin satirini al (model guncellense de tarihce kalir)."""
    if len(log_df) == 0:
        return log_df
    return (log_df.sort_values("predicted_at")
            .drop_duplicates(subset=["match_key"], keep="last")
            .reset_index(drop=True))


def join_with_actual(log_df: pd.DataFrame, matches_db: pd.DataFrame) -> pd.DataFrame:
    """Tahminleri DB'deki gercek sonuclarla join et.

    matches_db: load_matches() ciktisi — gercek sonuclar.
    Donus: log + gercek sonuc + dogru/yanlis flag'ler.
    """
    if len(log_df) == 0:
        return pd.DataFrame()
    log_df = get_latest_predictions_per_match(log_df)
    log_df["match_key"] = log_df.apply(
        lambda r: make_match_key(r["league"], r["match_date"], r["home_team"], r["away_team"]),
        axis=1,
    )

    # DB matches'i ayni key ile etiketle
    db = matches_db.copy()
    db["match_key"] = db.apply(
        lambda r: make_match_key(r["league"], r["match_date"], r["home_team"], r["away_team"]),
        axis=1,
    )
    db_subset = db[["match_key", "fthg", "ftag", "hthg", "htag", "ftr"]].dropna(subset=["fthg", "ftag"])

    merged = log_df.merge(db_subset, on="match_key", how="left")

    # Sonuc analizi (gercek oynanmis maclar icin)
    has_result = merged["fthg"].notna()
    merged["played"] = has_result

    def ms_match(row):
        if not row["played"]:
            return None
        pred = row["ms_pred"]
        return int(pred[0] == int(row["fthg"]) and pred[1] == int(row["ftag"]))

    def iy_match(row):
        if not row["played"]:
            return None
        pred = row["iy_pred"]
        return int(pred[0] == int(row["hthg"]) and pred[1] == int(row["htag"]))

    def x12_match(row):
        if not row["played"]:
            return None
        return int(row["nn_meta_1x2"] == row["ftr"])

    merged["ms_correct"] = merged.apply(ms_match, axis=1)
    merged["iy_correct"] = merged.apply(iy_match, axis=1)
    merged["1x2_correct"] = merged.apply(x12_match, axis=1)
    return merged
