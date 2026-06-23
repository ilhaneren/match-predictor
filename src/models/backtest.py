"""H1 + H2 modelleriyle birlesik IY-MS tahmini ve dogrulama (joint argmax)."""
from __future__ import annotations

import pickle
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

from src.db.database import get_connection
from src.models.dixon_coles import DixonColes
from src.models.train import MODEL_PATH

TEST_SEASON = "2025-26"
MAX_GOALS_PER_HALF = 7  # her yari icin ust limit; 8^4 = 4096 hucre / mac


def joint_predict(
    h1_model: DixonColes,
    h2_model: DixonColes,
    home: str,
    away: str,
    max_goals: int = MAX_GOALS_PER_HALF,
) -> tuple[int, int, int, int, float]:
    """4D joint argmax: (iy_h, iy_a, ms_h, ms_a, joint_prob)."""
    p1 = h1_model.score_matrix(home, away, max_goals=max_goals)  # (G+1, G+1)
    p2 = h2_model.score_matrix(home, away, max_goals=max_goals)
    # Indeksler: (iy_h, iy_a, h2_h, h2_a)
    joint = p1[:, :, None, None] * p2[None, None, :, :]
    flat_idx = int(joint.argmax())
    iy_h, iy_a, h2_h, h2_a = np.unravel_index(flat_idx, joint.shape)
    return int(iy_h), int(iy_a), int(iy_h + h2_h), int(iy_a + h2_a), float(joint.max())


def outcome(h: int, a: int) -> str:
    if h > a:
        return "H"
    if h < a:
        return "A"
    return "D"


def pct(x: int, n: int) -> str:
    return f"{100 * x / n:5.2f}%" if n > 0 else "  N/A"


def main() -> int:
    if not MODEL_PATH.exists():
        print("Model bulunamadi. Once calistirin: python -m src.models.train")
        return 1

    with open(MODEL_PATH, "rb") as f:
        models = pickle.load(f)

    with get_connection() as conn:
        df = pd.read_sql(
            """
            SELECT league, home_team, away_team, fthg, ftag, hthg, htag, ftr, htr
            FROM matches
            WHERE season = ?
              AND fthg IS NOT NULL AND ftag IS NOT NULL
              AND hthg IS NOT NULL AND htag IS NOT NULL
            """,
            conn,
            params=(TEST_SEASON,),
        )
    print(f"Test seti: {len(df)} mac  (sezon {TEST_SEASON})\n")

    overall: dict[str, int] = defaultdict(int)
    per_league: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    skipped = 0

    for _, row in df.iterrows():
        lig = row["league"]
        if lig not in models:
            skipped += 1
            continue
        h1_model = models[lig]["h1"]
        h2_model = models[lig]["h2"]
        if not (h1_model.has_team(row["home_team"]) and h1_model.has_team(row["away_team"])):
            skipped += 1
            continue

        iy_h, iy_a, ms_h, ms_a, _ = joint_predict(h1_model, h2_model, row["home_team"], row["away_team"])

        act_ms = (int(row["fthg"]), int(row["ftag"]))
        act_iy = (int(row["hthg"]), int(row["htag"]))

        ms_exact = (ms_h, ms_a) == act_ms
        iy_exact = (iy_h, iy_a) == act_iy
        ms_dir = outcome(ms_h, ms_a) == row["ftr"]
        iy_dir = outcome(iy_h, iy_a) == row["htr"]

        for d in (overall, per_league[lig]):
            d["total"] += 1
            d["ms_exact"] += int(ms_exact)
            d["iy_exact"] += int(iy_exact)
            d["both_exact"] += int(ms_exact and iy_exact)
            d["ms_1x2"] += int(ms_dir)
            d["iy_dir"] += int(iy_dir)

    print(f"Atlanan mac: {skipped}\n")

    print("=" * 60)
    print(" GENEL SONUC (Joint H1 + H2 Dixon-Coles)")
    print("=" * 60)
    n = overall["total"]
    print(f"  Test maci:                  {n}")
    print(f"  MS skor TAM dogru:          {overall['ms_exact']:>4}  ({pct(overall['ms_exact'], n)})")
    print(f"  IY skor TAM dogru:          {overall['iy_exact']:>4}  ({pct(overall['iy_exact'], n)})")
    print(f"  IY+MS HER IKISI tam dogru:  {overall['both_exact']:>4}  ({pct(overall['both_exact'], n)})  <-- ANA METRIK")
    print(f"  MS sonucu (1X2) dogru:      {overall['ms_1x2']:>4}  ({pct(overall['ms_1x2'], n)})")
    print(f"  IY sonucu dogru:            {overall['iy_dir']:>4}  ({pct(overall['iy_dir'], n)})")

    print("\n" + "=" * 60)
    print(" LIG BAZINDA")
    print("=" * 60)
    print(f"  {'Lig':<4} {'N':>4} {'MS skor':>9} {'IY skor':>9} {'Her iki':>9} {'MS 1X2':>9}")
    for lig in sorted(per_league):
        s = per_league[lig]
        n_l = s["total"]
        print(f"  {lig:<4} {n_l:>4} {pct(s['ms_exact'], n_l):>9} {pct(s['iy_exact'], n_l):>9} "
              f"{pct(s['both_exact'], n_l):>9} {pct(s['ms_1x2'], n_l):>9}")

    print("\n" + "=" * 60)
    print(" BASELINE (sabit en sik skor)")
    print("=" * 60)
    both_freq = df.groupby(["hthg", "htag", "fthg", "ftag"]).size().sort_values(ascending=False)
    top = both_freq.index[0]
    print(f"  En sik IY-MS kombinasyonu: IY {top[0]}-{top[1]}  MS {top[2]}-{top[3]}"
          f"  -> sabit tahmin acc: {100 * both_freq.iloc[0] / len(df):.2f}%")

    return 0


if __name__ == "__main__":
    sys.exit(main())
