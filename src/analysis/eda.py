"""Aciklayici veri analizi (EDA).

Model secimini yonlendirecek 7 ana analiz:
  1. MS skor frekansi
  2. IY skor frekansi
  3. Ev avantaji
  4. Gol dagiliminin Poisson uyumu (mean vs variance)
  5. IY -> MS gecis matrisi
  6. Lig bazli karsilastirma
  7. Bahis orani kalibrasyonu + bookmaker marji
"""
from __future__ import annotations

import statistics
import sys

from src.db.database import get_connection
from src.ingest.config import LEAGUES


def section(title: str) -> None:
    print(f"\n{'=' * 64}")
    print(f"  {title}")
    print('=' * 64)


def top_scores(cur, column_h: str, column_a: str, limit: int = 15) -> tuple[list, int]:
    rows = cur.execute(f"""
        SELECT {column_h} || '-' || {column_a} AS skor, COUNT(*) AS sayi
        FROM matches
        WHERE {column_h} IS NOT NULL AND {column_a} IS NOT NULL
        GROUP BY skor
        ORDER BY sayi DESC
        LIMIT ?
    """, (limit,)).fetchall()
    total = cur.execute(
        f"SELECT COUNT(*) FROM matches WHERE {column_h} IS NOT NULL AND {column_a} IS NOT NULL"
    ).fetchone()[0]
    return rows, total


def main() -> int:
    with get_connection() as conn:
        cur = conn.cursor()

        # ============================================================
        section("1. EN SIK GORULEN MAC SONU SKORLARI (Top 15)")
        # ============================================================
        rows, total = top_scores(cur, "fthg", "ftag", 15)
        print(f"  Veri: {total} mac\n")
        print(f"  {'Skor':<8} {'Sayi':>6} {'Oran':>8}")
        for skor, sayi in rows:
            print(f"  {skor:<8} {sayi:>6} {100 * sayi / total:>7.2f}%")
        cumulative = sum(s for _, s in rows) / total
        print(f"\n  Top 15 skor toplam veriyi karsilama orani: {100 * cumulative:.1f}%")

        # ============================================================
        section("2. EN SIK GORULEN ILK YARI SKORLARI (Top 10)")
        # ============================================================
        rows, total = top_scores(cur, "hthg", "htag", 10)
        print(f"  Veri: {total} mac\n")
        print(f"  {'IY Skor':<8} {'Sayi':>6} {'Oran':>8}")
        for skor, sayi in rows:
            print(f"  {skor:<8} {sayi:>6} {100 * sayi / total:>7.2f}%")

        # ============================================================
        section("3. EV AVANTAJI")
        # ============================================================
        st = cur.execute("""
            SELECT
                AVG(fthg) AS avg_h,
                AVG(ftag) AS avg_a,
                SUM(CASE WHEN ftr='H' THEN 1 ELSE 0 END) * 1.0 / COUNT(*) AS hw,
                SUM(CASE WHEN ftr='D' THEN 1 ELSE 0 END) * 1.0 / COUNT(*) AS d,
                SUM(CASE WHEN ftr='A' THEN 1 ELSE 0 END) * 1.0 / COUNT(*) AS aw,
                AVG(hthg) AS avg_hth,
                AVG(htag) AS avg_hta
            FROM matches
            WHERE ftr IS NOT NULL
        """).fetchone()
        print(f"  Ortalama ev sahibi gol (MS):   {st[0]:.3f}")
        print(f"  Ortalama deplasman gol (MS):   {st[1]:.3f}")
        print(f"  Ev avantaji (gol farki):       {st[0] - st[1]:+.3f}")
        print(f"  Ortalama ev gol (IY):          {st[5]:.3f}")
        print(f"  Ortalama deplasman gol (IY):   {st[6]:.3f}")
        print(f"\n  Ev sahibi galibiyet: {100 * st[2]:>5.1f}%")
        print(f"  Beraberlik:          {100 * st[3]:>5.1f}%")
        print(f"  Deplasman galibiyet: {100 * st[4]:>5.1f}%")

        # ============================================================
        section("4. GOL DAGILIMI: POISSON UYUMU")
        # ============================================================
        # Poisson icin mean ≈ variance bekleriz. Uzaklik buyukse Negatif Binom gerekebilir.
        for label, col in [("Ev sahibi (MS)", "fthg"), ("Deplasman (MS)", "ftag"),
                           ("Ev sahibi (IY)", "hthg"), ("Deplasman (IY)", "htag")]:
            vals = [r[0] for r in cur.execute(
                f"SELECT {col} FROM matches WHERE {col} IS NOT NULL"
            ).fetchall()]
            m = statistics.mean(vals)
            v = statistics.variance(vals)
            ratio = v / m if m else 0
            uyum = "Poisson uygun" if 0.9 <= ratio <= 1.15 else "sapma var"
            print(f"  {label:<18} mean={m:.3f}  var={v:.3f}  var/mean={ratio:.3f}  -> {uyum}")

        # ============================================================
        section("5. IY -> MS GECIS (En sik 6 IY skoru icin)")
        # ============================================================
        top_ht = cur.execute("""
            SELECT hthg, htag, COUNT(*) AS sayi
            FROM matches
            WHERE hthg IS NOT NULL AND htag IS NOT NULL
            GROUP BY hthg, htag
            ORDER BY sayi DESC
            LIMIT 6
        """).fetchall()
        for hthg, htag, ht_count in top_ht:
            ft = cur.execute("""
                SELECT fthg || '-' || ftag AS skor, COUNT(*) AS sayi
                FROM matches
                WHERE hthg=? AND htag=?
                GROUP BY skor
                ORDER BY sayi DESC
                LIMIT 5
            """, (hthg, htag)).fetchall()
            ht_lead = "EV" if hthg > htag else ("DEPLASMAN" if htag > hthg else "ESIT")
            print(f"\n  IY {hthg}-{htag}  ({ht_count} mac, IY lider: {ht_lead}):")
            for skor, sayi in ft:
                print(f"    -> MS {skor:<6} {100 * sayi / ht_count:>5.1f}%")

        # IY lider takim kac kez MS'de de kazandi
        print("\n  IY -> MS sonuc gecisi:")
        gecis = cur.execute("""
            SELECT
                htr,
                ftr,
                COUNT(*) AS sayi
            FROM matches
            WHERE htr IS NOT NULL AND ftr IS NOT NULL
            GROUP BY htr, ftr
        """).fetchall()
        ht_totals: dict[str, int] = {}
        for htr, _, sayi in gecis:
            ht_totals[htr] = ht_totals.get(htr, 0) + sayi
        print(f"  {'IY':<3} {'->':<3} {'MS':<3} {'Sayi':>5} {'Oran':>7}")
        for htr, ftr, sayi in sorted(gecis):
            print(f"  {htr:<3} {'->':<3} {ftr:<3} {sayi:>5} {100 * sayi / ht_totals[htr]:>6.1f}%")

        # ============================================================
        section("6. LIG BAZLI KARSILASTIRMA")
        # ============================================================
        rows = cur.execute("""
            SELECT
                league,
                COUNT(*) AS n,
                AVG(fthg + ftag) AS gpm,
                AVG(fthg) AS avg_h,
                AVG(ftag) AS avg_a,
                SUM(CASE WHEN ftr='H' THEN 1 ELSE 0 END) * 100.0 / COUNT(*) AS hwp,
                SUM(CASE WHEN ftr='D' THEN 1 ELSE 0 END) * 100.0 / COUNT(*) AS dp,
                AVG(hthg + htag) AS iy_gpm
            FROM matches
            WHERE ftr IS NOT NULL
            GROUP BY league
            ORDER BY gpm DESC
        """).fetchall()
        print(f"  {'Lig':<4} {'N':>5} {'MS gol/mac':>11} {'IY gol/mac':>11} "
              f"{'AvgEv':>6} {'AvgDep':>7} {'EvGal%':>7} {'Bera%':>6}")
        for lig, n, gpm, ah, aa, hwp, dp, iy_gpm in rows:
            name = LEAGUES.get(lig, lig)[:14]
            print(f"  {lig:<4} {n:>5} {gpm:>11.2f} {iy_gpm:>11.2f} "
                  f"{ah:>6.2f} {aa:>7.2f} {hwp:>6.1f}% {dp:>5.1f}%")

        # ============================================================
        section("7. BAHIS ORANI KALIBRASYONU (Bet365 acilis - ev galibiyet)")
        # ============================================================
        bins = [(0.0, 0.2), (0.2, 0.35), (0.35, 0.5),
                (0.5, 0.65), (0.65, 0.8), (0.8, 1.0)]
        print(f"  {'Implied araligi':<18} {'N':>5} {'Implied':>9} {'Gerceklesen':>13} {'Fark':>8}")
        for lo, hi in bins:
            r = cur.execute("""
                SELECT
                    COUNT(*) AS n,
                    AVG(1.0 / b365h) AS implied,
                    AVG(CASE WHEN ftr='H' THEN 1.0 ELSE 0.0 END) AS actual
                FROM matches
                WHERE b365h IS NOT NULL AND ftr IS NOT NULL
                  AND (1.0 / b365h) >= ? AND (1.0 / b365h) < ?
            """, (lo, hi)).fetchone()
            n, implied, actual = r
            if n and n > 0:
                aralik = f"{lo:.2f}-{hi:.2f}"
                print(f"  {aralik:<18} {n:>5} {implied:>9.3f} {actual:>13.3f} "
                      f"{actual - implied:>+8.3f}")

        margin = cur.execute("""
            SELECT AVG(1.0 / b365h + 1.0 / b365d + 1.0 / b365a - 1.0)
            FROM matches
            WHERE b365h IS NOT NULL
        """).fetchone()[0]
        print(f"\n  Ortalama bookmaker marji (acilis): {100 * margin:.2f}%")

        # Kapanis orani daha keskin midir?
        margin_c = cur.execute("""
            SELECT AVG(1.0 / b365ch + 1.0 / b365cd + 1.0 / b365ca - 1.0)
            FROM matches
            WHERE b365ch IS NOT NULL
        """).fetchone()[0]
        print(f"  Ortalama bookmaker marji (kapanis): {100 * margin_c:.2f}%")

    return 0


if __name__ == "__main__":
    sys.exit(main())
