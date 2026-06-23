"""Berrar ratings hyperparameter aramasi (Optuna).

Orijinal makale PSO kullaniyordu. Bayesian search ile ayni isi yapariz.

Objektif: 2024-25 sezonunda Berrar'in kendi gol tahminlerinin MSE'sini dusur.
Bu objektif gercek bahis/sonuc accuracy degil ama Berrar'in **iyi kalibre**
olmasini saglayarak XGBoost'a temiz sinyal gondermesini garanti eder.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import optuna
import pandas as pd

from src.db.database import get_connection
from src.features.build import compute_berrar

BEST_BERRAR_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "best_berrar.json"
VAL_SEASON = "2024-25"  # En guncel tam sezon (test 2025-26 olduğu için Berrar tuning'de görmüyor)
N_TRIALS = 60


def load_history() -> pd.DataFrame:
    with get_connection() as conn:
        df = pd.read_sql(
            """
            SELECT id, league, season, match_date, home_team, away_team, fthg, ftag
            FROM matches
            WHERE fthg IS NOT NULL AND ftag IS NOT NULL
            ORDER BY match_date, id
            """,
            conn,
        )
    df["match_date"] = pd.to_datetime(df["match_date"])
    return df


def make_objective(df: pd.DataFrame):
    def objective(trial):
        params = {
            "alpha":    trial.suggest_float("alpha", 3.0, 10.0),
            "beta_h":   trial.suggest_float("beta_h", 0.1, 3.0),
            "beta_a":   trial.suggest_float("beta_a", 0.1, 3.0),
            "gamma_h":  trial.suggest_float("gamma_h", -1.5, 1.5),
            "gamma_a":  trial.suggest_float("gamma_a", -1.5, 1.5),
            "omega_oh": trial.suggest_float("omega_oh", 0.01, 0.8),
            "omega_dh": trial.suggest_float("omega_dh", 0.01, 0.8),
            "omega_oa": trial.suggest_float("omega_oa", 0.01, 0.8),
            "omega_da": trial.suggest_float("omega_da", 0.01, 0.8),
        }
        berrar_df, _ = compute_berrar(df, **params)
        merged = df.merge(berrar_df, on="id", how="left")
        val = merged[merged["season"] == VAL_SEASON]
        if len(val) == 0:
            return float("inf")
        err_h = (val["fthg"] - val["berrar_exp_home_goals"]) ** 2
        err_a = (val["ftag"] - val["berrar_exp_away_goals"]) ** 2
        return float(0.5 * (err_h.mean() + err_a.mean()))
    return objective


def main() -> int:
    df = load_history()
    print(f"Toplam {len(df)} mac yuklendi")
    print(f"Val sezonu (objektif): {VAL_SEASON}\n")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )

    def callback(study, trial):
        if trial.value is not None and trial.number % 5 == 0:
            print(f"  Trial {trial.number:>3}: MSE = {trial.value:.4f}  "
                  f"(best: {study.best_value:.4f})")

    study.optimize(make_objective(df), n_trials=N_TRIALS, callbacks=[callback])

    print(f"\n=== EN IYI BERRAR PARAMETRELERI ===")
    print(f"Val MSE: {study.best_value:.4f}")
    for k, v in study.best_params.items():
        print(f"  {k}: {v:.4f}")

    # Default ile karşılaştır
    print("\n=== DEFAULT ILE KARSILASTIRMA ===")
    default_berrar, _ = compute_berrar(df)
    merged = df.merge(default_berrar, on="id", how="left")
    val = merged[merged["season"] == VAL_SEASON]
    err_h = (val["fthg"] - val["berrar_exp_home_goals"]) ** 2
    err_a = (val["ftag"] - val["berrar_exp_away_goals"]) ** 2
    default_mse = float(0.5 * (err_h.mean() + err_a.mean()))
    print(f"Default MSE: {default_mse:.4f}")
    print(f"Tuned MSE:   {study.best_value:.4f}")
    print(f"İyileşme:    {100 * (default_mse - study.best_value) / default_mse:.1f}%")

    BEST_BERRAR_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BEST_BERRAR_PATH, "w") as f:
        json.dump(study.best_params, f, indent=2)
    print(f"\nKaydedildi: {BEST_BERRAR_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
