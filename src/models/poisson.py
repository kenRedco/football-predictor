"""Multiplicative Poisson model for match outcome probabilities.

Predicted expected goals:
    λ_home = home_attack × away_defense × mean_home_goals_in_training
    λ_away = away_attack × home_defense × mean_away_goals_in_training

attack/defense features are the strength ratios computed in Stage 3.
Probabilities are derived by summing the Poisson PMF joint distribution.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import poisson as sp_poisson

from src.models.base import BasePredictor
from src.models.features_config import PROB_COLS

_MAX_GOALS = 10
_MIN_LAMBDA = 0.05


class PoissonPredictor(BasePredictor):
    def __init__(self, max_goals: int = _MAX_GOALS) -> None:
        self._max_goals = max_goals
        self._home_mean: float | None = None
        self._away_mean: float | None = None

    def fit(self, df: pd.DataFrame) -> "PoissonPredictor":
        done = df[df["home_goals"].notna() & df["away_goals"].notna()]
        if done.empty:
            raise ValueError("No completed matches in training data")
        self._home_mean = float(done["home_goals"].mean())
        self._away_mean = float(done["away_goals"].mean())
        return self

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        if self._home_mean is None or self._away_mean is None:
            raise RuntimeError("Call fit() before predict_proba()")

        records: list[dict[str, float]] = []
        for _, row in df.iterrows():
            lh = float(row.get("home_attack") or 1.0) * float(row.get("away_defense") or 1.0) * self._home_mean
            la = float(row.get("away_attack") or 1.0) * float(row.get("home_defense") or 1.0) * self._away_mean
            lh = max(lh, _MIN_LAMBDA)
            la = max(la, _MIN_LAMBDA)
            records.append(_match_probs(lh, la, self._max_goals))

        result = pd.DataFrame(records, index=df.index)
        return self._enforce_prob_cols(result)


# ── Core Poisson math ────────────────────────────────────────────────────────


def _match_probs(lh: float, la: float, max_g: int = _MAX_GOALS) -> dict[str, float]:
    """Compute all match probabilities from two Poisson rate parameters."""
    rng = np.arange(max_g + 1)
    h_pmf = sp_poisson.pmf(rng, lh)
    a_pmf = sp_poisson.pmf(rng, la)
    mat = np.outer(h_pmf, a_pmf)  # mat[i,j] = P(home=i, away=j)

    p_home = float(np.tril(mat, -1).sum())   # i > j
    p_draw = float(np.diag(mat).sum())        # i == j
    p_away = float(np.triu(mat, 1).sum())     # j > i
    # Normalise to absorb Poisson tail truncation error
    total_1x2 = p_home + p_draw + p_away
    if total_1x2 > 0:
        p_home, p_draw, p_away = p_home / total_1x2, p_draw / total_1x2, p_away / total_1x2

    # Over 2.5 — vectorised index comparison
    i_grid, j_grid = np.meshgrid(rng, rng, indexing="ij")
    p_over_25 = float(mat[i_grid + j_grid > 2].sum())

    # BTTS = P(home>0 AND away>0) = 1 - P(home=0) - P(away=0) + P(home=0,away=0)
    p_btts = float(np.clip(1.0 - h_pmf[0] - a_pmf[0] + mat[0, 0], 0.0, 1.0))

    return {
        "prob_home": p_home,
        "prob_draw": p_draw,
        "prob_away": p_away,
        "prob_over_25": p_over_25,
        "prob_btts": p_btts,
        "lambda_home": lh,
        "lambda_away": la,
    }
