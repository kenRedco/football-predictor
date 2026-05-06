"""Column taxonomy shared by all prediction models."""
from __future__ import annotations

import pandas as pd

# Columns that are metadata or raw targets — excluded from the feature matrix
_META: frozenset[str] = frozenset(
    [
        "match_id", "kickoff_utc", "league_id", "season", "matchday",
        "home_team_id", "away_team_id",
        "home_goals", "away_goals", "home_xg", "away_xg",
        "result", "over_25", "btts", "total_goals",
        # diagnostic outputs from some models
        "lambda_home", "lambda_away",
    ]
)

# Standard probability output columns produced by every BasePredictor
PROB_COLS: list[str] = ["prob_home", "prob_draw", "prob_away", "prob_over_25", "prob_btts"]

# Minimal columns required by PoissonPredictor
POISSON_COLS: list[str] = ["home_attack", "home_defense", "away_attack", "away_defense"]


def feature_cols(df: pd.DataFrame) -> list[str]:
    """Return sorted list of numeric, non-meta columns suitable as model inputs."""
    return sorted(
        c
        for c in df.columns
        if c not in _META
        and pd.api.types.is_numeric_dtype(df[c])
    )
