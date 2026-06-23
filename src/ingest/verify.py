"""Yuklenen verinin saglik kontrolu."""
from __future__ import annotations

import sys

from src.db.database import get_connection
from src.ingest.config import LEAGUES


def main() -> int:
    with get_connection() as conn:
        cur = conn.cursor()

        total = cur.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
        print(f"Toplam mac sayisi: {total}")
        if total == 0:
            print("Veritabani bos. Once download + load calistirin.")
            return 1

        print("\nLig x Sezon dagilimi:")
        rows = cur.execute("""
            SELECT league, season, COUNT(*)
            FROM matches
            GROUP BY league, season
            ORDER BY season, league
        """).fetchall()
        for league, season, count in rows:
            league_name = LEAGUES.get(league, league)
            print(f"  {season}  {league:4s} ({league_name:15s}): {count:4d} mac")

        teams = cur.execute("""
            SELECT COUNT(DISTINCT t) FROM (
                SELECT home_team AS t FROM matches
                UNION
                SELECT away_team AS t FROM matches
            )
        """).fetchone()[0]
        print(f"\nOzgun takim sayisi: {teams}")

        missing_ht = cur.execute(
            "SELECT COUNT(*) FROM matches WHERE hthg IS NULL OR htag IS NULL"
        ).fetchone()[0]
        print(f"Ilk yari skoru eksik: {missing_ht} / {total}  ({100 * missing_ht / total:.1f}%)")

        missing_odds = cur.execute(
            "SELECT COUNT(*) FROM matches WHERE b365h IS NULL OR b365d IS NULL OR b365a IS NULL"
        ).fetchone()[0]
        print(f"Acilis bahis orani eksik: {missing_odds} / {total}  ({100 * missing_odds / total:.1f}%)")

        missing_close = cur.execute(
            "SELECT COUNT(*) FROM matches WHERE b365ch IS NULL OR b365cd IS NULL OR b365ca IS NULL"
        ).fetchone()[0]
        print(f"Kapanis bahis orani eksik: {missing_close} / {total}  ({100 * missing_close / total:.1f}%)")

        date_range = cur.execute(
            "SELECT MIN(match_date), MAX(match_date) FROM matches"
        ).fetchone()
        print(f"\nTarih araligi: {date_range[0]} -> {date_range[1]}")

        print("\nOrnek 3 kayit:")
        sample = cur.execute("""
            SELECT match_date, league, home_team, away_team,
                   hthg, htag, fthg, ftag, b365h, b365d, b365a
            FROM matches
            ORDER BY match_date DESC
            LIMIT 3
        """).fetchall()
        for r in sample:
            print(f"  {r[0]} {r[1]:4s} {r[2]:18s} vs {r[3]:18s}  IY {r[4]}-{r[5]}  MS {r[6]}-{r[7]}  odds {r[8]}/{r[9]}/{r[10]}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
