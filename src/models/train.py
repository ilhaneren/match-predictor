"""Lig basina 1. yari (H1) ve 2. yari (H2) icin ayri Dixon-Coles modeli egitir.

Eski yaklasimdaki bagimsiz IY/MS modelleri yerine, joint dagilimi yapisal
olarak garanti eden iki-yari ayrismasi:
    IY skoru = (h1_h, h1_a)
    MS skoru = (h1_h + h2_h, h1_a + h2_a)
"""
from __future__ import annotations

import math
import pickle
import sys
from pathlib import Path

import pandas as pd

from src.db.database import get_connection
from src.ingest.config import LEAGUES
from src.models.dixon_coles import DixonColes

MODEL_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "models.pkl"
TRAIN_SEASONS: tuple[str, ...] = ("2023-24", "2024-25")


def load_training_data() -> pd.DataFrame:
    placeholders = ",".join("?" * len(TRAIN_SEASONS))
    sql = f"""
        SELECT league, home_team, away_team, fthg, ftag, hthg, htag
        FROM matches
        WHERE season IN ({placeholders})
          AND fthg IS NOT NULL AND ftag IS NOT NULL
          AND hthg IS NOT NULL AND htag IS NOT NULL
    """
    with get_connection() as conn:
        df = pd.read_sql(sql, conn, params=TRAIN_SEASONS)

    df["h2hg"] = df["fthg"] - df["hthg"]
    df["h2ag"] = df["ftag"] - df["htag"]
    # IY > MS olan tutarsiz satirlari at (CSV hatasi kaynakli olabilir)
    bad = (df["h2hg"] < 0) | (df["h2ag"] < 0)
    if bad.any():
        print(f"UYARI: {int(bad.sum())} tutarsiz satir atildi (IY > MS).")
        df = df[~bad]
    return df


def main() -> int:
    df = load_training_data()
    print(f"Egitim verisi: {len(df)} mac  (sezonlar: {', '.join(TRAIN_SEASONS)})\n")

    models: dict[str, dict[str, DixonColes]] = {}
    for league in LEAGUES:
        sub = df[df["league"] == league]
        teams = sorted(set(sub["home_team"]).union(sub["away_team"]))
        print(f"=== {league} ({LEAGUES[league]}) ===")
        print(f"  {len(sub):>4} mac, {len(teams):>2} takim")

        h1_matches = list(
            sub[["home_team", "away_team", "hthg", "htag"]].itertuples(index=False, name=None)
        )
        h2_matches = list(
            sub[["home_team", "away_team", "h2hg", "h2ag"]].itertuples(index=False, name=None)
        )

        h1 = DixonColes(teams).fit(h1_matches)
        h2 = DixonColes(teams).fit(h2_matches)

        gamma_h1 = math.exp(h1.params[2 * h1.n - 1])
        gamma_h2 = math.exp(h2.params[2 * h2.n - 1])
        print(f"  1.yari (H1): converged={h1.converged}  NLL={h1.nll:.1f}  "
              f"gamma={gamma_h1:.3f}  rho={h1.params[2 * h1.n]:.3f}")
        print(f"  2.yari (H2): converged={h2.converged}  NLL={h2.nll:.1f}  "
              f"gamma={gamma_h2:.3f}  rho={h2.params[2 * h2.n]:.3f}")

        models[league] = {"h1": h1, "h2": h2}

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(models, f)
    print(f"\nModeller kaydedildi: {MODEL_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
