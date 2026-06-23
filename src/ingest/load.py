"""data/raw/ altındaki CSV'leri SQLite'a yükler."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from src.db.database import get_connection, init_schema
from src.ingest.config import LEAGUES, SEASONS

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

# football-data.co.uk CSV sütunu -> DB sütunu
COLUMN_MAP = {
    "Date":     "match_date",
    "HomeTeam": "home_team",
    "AwayTeam": "away_team",
    "FTHG":     "fthg",
    "FTAG":     "ftag",
    "FTR":      "ftr",
    "HTHG":     "hthg",
    "HTAG":     "htag",
    "HTR":      "htr",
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
    "B365C>2.5": "b365_co25",
    "B365C<2.5": "b365_cu25",
    "AHh":      "ahh",
    "B365AHH":  "b365_ahh",
    "B365AHA":  "b365_aha",
    "AHCh":     "ahch",
    "B365CAHH": "b365_cahh",
    "B365CAHA": "b365_caha",
    # Mac istatistikleri (sut, korner, kart)
    "HS":       "hs",
    "AS":       "as_",
    "HST":      "hst",
    "AST":      "ast",
    "HC":       "hc",
    "AC":       "ac",
    "HF":       "hf",
    "AF":       "af",
    "HY":       "hy",
    "AY":       "ay",
    "HR":       "hr",
    "AR":       "ar",
}


def parse_date(value: str) -> str | None:
    """CSV tarihi 'DD/MM/YY' veya 'DD/MM/YYYY' olabilir -> ISO 'YYYY-MM-DD'."""
    if pd.isna(value):
        return None
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return pd.to_datetime(value, format=fmt).strftime("%Y-%m-%d")
        except (ValueError, TypeError):
            continue
    return None


def load_csv(path: Path, league: str, season: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip")
    # İlgili sütunları seç; eksik olanları None bırak
    available = {csv_col: db_col for csv_col, db_col in COLUMN_MAP.items() if csv_col in df.columns}
    df = df[list(available.keys())].rename(columns=available)

    # Eksik sütunları None ile doldur (şema bekliyor)
    for db_col in COLUMN_MAP.values():
        if db_col not in df.columns:
            df[db_col] = None

    df["match_date"] = df["match_date"].apply(parse_date)
    df["league"] = league
    df["season"] = season

    # Tarihi veya takımları olmayan satırlar (CSV sonundaki boş satırlar) silinir
    df = df.dropna(subset=["match_date", "home_team", "away_team"])
    return df


def insert_matches(df: pd.DataFrame) -> int:
    cols = [
        "league", "season", "match_date", "home_team", "away_team",
        "fthg", "ftag", "ftr", "hthg", "htag", "htr",
        "b365h", "b365d", "b365a", "b365ch", "b365cd", "b365ca",
        "psh", "psd", "psa", "psch", "pscd", "psca",
        "maxh", "maxd", "maxa", "avgh", "avgd", "avga",
        "bfeh", "bfed", "bfea",
        "b365_o25", "b365_u25", "b365_co25", "b365_cu25",
        "ahh", "b365_ahh", "b365_aha",
        "ahch", "b365_cahh", "b365_caha",
        "hs", "as_", "hst", "ast", "hc", "ac",
        "hf", "af", "hy", "ay", "hr", "ar",
    ]
    rows = list(df[cols].itertuples(index=False, name=None))
    sql = f"""
        INSERT OR IGNORE INTO matches ({', '.join(cols)})
        VALUES ({', '.join('?' * len(cols))})
    """
    with get_connection() as conn:
        cur = conn.executemany(sql, rows)
        return cur.rowcount


def main() -> int:
    init_schema()
    total_inserted = 0
    for season_label in SEASONS:
        for league_code in LEAGUES:
            path = RAW_DIR / f"{season_label}_{league_code}.csv"
            if not path.exists():
                print(f"  [SKIP] {path.name} bulunamadı", flush=True)
                continue
            try:
                df = load_csv(path, league_code, season_label)
                inserted = insert_matches(df)
                total_inserted += inserted
                print(f"  [OK]   {path.name:25s} {len(df):3d} satir okundu, {inserted:3d} yeni kayit", flush=True)
            except Exception as e:
                print(f"  [FAIL] {path.name}: {e}", flush=True)
    print(f"\nToplam yeni kayit: {total_inserted}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
