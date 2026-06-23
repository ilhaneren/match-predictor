"""Dixon-Coles (1997) modifiyeli Poisson skor modeli.

Standart bagimsiz Poisson, dusuk skorlari (0-0, 1-0, 0-1, 1-1) eksik tahmin
eder. Dixon-Coles, tau(x, y) korelasyon terimiyle bu dort hucreyi duzeltir.

Parametrelendirme:
    log(lambda_home) = log(alpha_home) + log(beta_away) + log(gamma)
    log(lambda_away) = log(alpha_away) + log(beta_home)
    alpha: takim saldiri gucu  (kisitlama: sum(log alpha) = 0)
    beta:  takim savunma gucu
    gamma: ev avantaji (multiplicative)
    rho:   tau duzeltme parametresi (genelde -0.2..0 araliginda)
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import poisson


class DixonColes:
    def __init__(self, teams: list[str]) -> None:
        self.teams: list[str] = list(teams)
        self.idx: dict[str, int] = {t: i for i, t in enumerate(self.teams)}
        self.n: int = len(self.teams)
        self.params: np.ndarray | None = None
        self.converged: bool = False
        self.nll: float = float("inf")

    # Layout (boyut: 2n + 1):
    #   [0       .. n-2 ]  : ilk (n-1) log_alpha (sonuncusu kisitlamadan turetilir)
    #   [n-1     .. 2n-2]  : n adet log_beta
    #   [2n-1            ]  : log_gamma (ev avantaji)
    #   [2n              ]  : rho

    def _unpack(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        la = np.empty(self.n)
        la[: self.n - 1] = p[: self.n - 1]
        la[self.n - 1] = -np.sum(p[: self.n - 1])  # sum(log alpha) = 0
        lb = p[self.n - 1 : 2 * self.n - 1]
        lg = float(p[2 * self.n - 1])
        rho = float(p[2 * self.n])
        return la, lb, lg, rho

    def _nll(
        self,
        p: np.ndarray,
        h_idx: np.ndarray,
        a_idx: np.ndarray,
        hg: np.ndarray,
        ag: np.ndarray,
    ) -> float:
        la, lb, lg, rho = self._unpack(p)
        log_lam = la[h_idx] + lb[a_idx] + lg
        log_mu = la[a_idx] + lb[h_idx]
        lam = np.exp(log_lam)
        mu = np.exp(log_mu)

        # log Poisson pmf (vektorize)
        ll = -lam + hg * log_lam - gammaln(hg + 1)
        ll += -mu + ag * log_mu - gammaln(ag + 1)

        # tau duzeltmesi: yalnizca {0,1} x {0,1} kosesinde
        tau = np.ones_like(lam)
        m00 = (hg == 0) & (ag == 0)
        m01 = (hg == 0) & (ag == 1)
        m10 = (hg == 1) & (ag == 0)
        m11 = (hg == 1) & (ag == 1)
        tau[m00] = 1 - lam[m00] * mu[m00] * rho
        tau[m01] = 1 + lam[m01] * rho
        tau[m10] = 1 + mu[m10] * rho
        tau[m11] = 1 - rho
        tau = np.maximum(tau, 1e-10)  # negatife sapan rho icin koruma
        ll += np.log(tau)

        return -float(np.sum(ll))

    def fit(self, matches: list[tuple[str, str, int, int]]) -> "DixonColes":
        h_idx = np.array([self.idx[m[0]] for m in matches], dtype=np.int64)
        a_idx = np.array([self.idx[m[1]] for m in matches], dtype=np.int64)
        hg = np.array([m[2] for m in matches], dtype=np.int64)
        ag = np.array([m[3] for m in matches], dtype=np.int64)

        x0 = np.zeros(2 * self.n + 1)
        x0[2 * self.n - 1] = 0.25   # log_gamma baslangic (gamma ~1.28)
        x0[2 * self.n] = -0.05      # rho baslangic

        bounds = (
            [(-3.0, 3.0)] * (self.n - 1)  # log alpha (n-1 serbest)
            + [(-3.0, 3.0)] * self.n      # log beta
            + [(-0.5, 1.5)]               # log gamma
            + [(-0.3, 0.1)]               # rho
        )

        result = minimize(
            self._nll,
            x0,
            args=(h_idx, a_idx, hg, ag),
            method="L-BFGS-B",
            bounds=bounds,
        )
        self.params = result.x
        self.converged = bool(result.success)
        self.nll = float(result.fun)
        return self

    def has_team(self, team: str) -> bool:
        return team in self.idx

    def score_matrix(self, home: str, away: str, max_goals: int = 8) -> np.ndarray:
        if self.params is None:
            raise RuntimeError("Model henuz fit edilmedi.")
        la, lb, lg, rho = self._unpack(self.params)
        h, a = self.idx[home], self.idx[away]
        lam = float(np.exp(la[h] + lb[a] + lg))
        mu = float(np.exp(la[a] + lb[h]))

        x = np.arange(max_goals + 1)
        ph = poisson.pmf(x, lam)
        pa = poisson.pmf(x, mu)
        m = np.outer(ph, pa)

        m[0, 0] *= 1 - lam * mu * rho
        m[0, 1] *= 1 + lam * rho
        m[1, 0] *= 1 + mu * rho
        m[1, 1] *= 1 - rho

        m = np.maximum(m, 0.0)
        total = m.sum()
        if total > 0:
            m /= total
        return m

    def predict_score(self, home: str, away: str) -> tuple[int, int, float]:
        m = self.score_matrix(home, away)
        h, a = np.unravel_index(int(m.argmax()), m.shape)
        return int(h), int(a), float(m[h, a])

    def predict_outcome(self, home: str, away: str) -> tuple[float, float, float]:
        m = self.score_matrix(home, away)
        p_h = float(np.tril(m, -1).sum())
        p_d = float(np.diag(m).sum())
        p_a = float(np.triu(m, 1).sum())
        return p_h, p_d, p_a
