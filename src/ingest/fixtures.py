"""Yaklasan maclari football-data.co.uk/fixtures.csv'den ceker.

Bu dosya genellikle onumuzdeki 1-2 haftalik mac listesini icerir.
Bahis oranlari da dahildir (B365H/D/A vb).
"""
from __future__ import annotations

import io
import sys
from datetime import datetime

import pandas as pd
import requests

from src.ingest.config import LEAGUES

FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
TIMEOUT_SECONDS = 30


def fetch_fixtures_csv() -> pd.DataFrame:
    """Ham fixtures CSV'sini indir."""
    resp = requests.get(FIXTURES_URL, timeout=TIMEOUT_SECONDS)
    resp.raise_for_status()
    return pd.read_csv(io.BytesIO(resp.content), encoding="utf-8-sig", on_bad_lines="skip")


def parse_fixtures(df: pd.DataFrame, only_future: bool = True) -> pd.DataFrame:
    """5 buyuk ligi filtrele, sutunlari normalize et."""
    if "Div" not in df.columns:
        raise ValueError(f"Beklenen 'Div' sutunu bulunamadi. Sutunlar: {list(df.columns)[:10]}")

    df = df[df["Div"].isin(LEAGUES)].copy()
    if len(df) == 0:
        return df

    # Tarih: once DD/MM/YYYY, sonra DD/MM/YY dene
    parsed = pd.to_datetime(df["Date"], format="%d/%m/%Y", errors="coerce")
    if parsed.isna().any():
        alt = pd.to_datetime(df["Date"], format="%d/%m/%y", errors="coerce")
        parsed = parsed.fillna(alt)
    df["match_date"] = parsed
    df = df.dropna(subset=["match_date"]).copy()

    cols = {
        "Div": "league",
        "HomeTeam": "home_team",
        "AwayTeam": "away_team",
        "B365H":    "b365h",
        "B365D":    "b365d",
        "B365A":    "b365a",
        "B365CH":   "b365ch",
        "B365CD":   "b365cd",
        "B365CA":   "b365ca",
        "PSH":      "psh",
        "PSD":      "psd",
        "PSA":      "psa",
        "PSCH":     "psch",
        "PSCD":     "pscd",
        "PSCA":     "psca",
        "MaxH":     "maxh",
        "MaxD":     "maxd",
        "MaxA":     "maxa",
        "AvgH":     "avgh",
        "AvgD":     "avgd",
        "AvgA":     "avga",
        "BFEH":     "bfeh",
        "BFED":     "bfed",
        "BFEA":     "bfea",
        "B365>2.5": "b365_o25",
        "B365<2.5": "b365_u25",
        "AHh":      "ahh",
        "B365AHH":  "b365_ahh",
        "B365AHA":  "b365_aha",
    }
    keep = [c for c in cols if c in df.columns]
    out = df[keep + ["match_date"]].rename(columns=cols)

    # Eksik sutunlari NaN doldur (XGBoost handle eder)
    for col in cols.values():
        if col not in out.columns:
            out[col] = float("nan")

    if only_future:
        today = pd.Timestamp(datetime.now().date())
        out = out[out["match_date"] >= today]

    return out.sort_values(["match_date", "league"]).reset_index(drop=True)


def main() -> int:
    raw = fetch_fixtures_csv()
    print(f"Ham veri: {len(raw)} satir")
    fixtures = parse_fixtures(raw, only_future=True)
    print(f"5 buyuk lig + yaklasan: {len(fixtures)} mac")
    if len(fixtures):
        with pd.option_context("display.max_rows", None, "display.width", 120):
            print(fixtures.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
