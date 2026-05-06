"""BasePredictor ABC — common interface for all prediction models."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import joblib
import pandas as pd

from src.models.features_config import PROB_COLS


class BasePredictor(ABC):
    """Fit on a feature DataFrame; predict 5 probability columns.

    Output columns (always in this order): prob_home, prob_draw, prob_away,
    prob_over_25, prob_btts.
    """

    @abstractmethod
    def fit(self, df: pd.DataFrame) -> "BasePredictor":
        """Train on completed matches (rows where result is not NaN). Returns self."""
        ...

    @abstractmethod
    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return DataFrame indexed like `df` with exactly the PROB_COLS columns."""
        ...

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "BasePredictor":
        obj = joblib.load(path)
        if not isinstance(obj, BasePredictor):
            raise TypeError(f"Expected BasePredictor, got {type(obj).__name__}")
        return obj

    # ------------------------------------------------------------------
    # Shared helper
    # ------------------------------------------------------------------

    @staticmethod
    def _enforce_prob_cols(df: pd.DataFrame) -> pd.DataFrame:
        """Clip to [0,1] and re-normalise 1X2 to sum to 1."""
        df = df.copy()
        for col in PROB_COLS:
            df[col] = df[col].clip(0.0, 1.0)
        total = df[["prob_home", "prob_draw", "prob_away"]].sum(axis=1)
        for col in ("prob_home", "prob_draw", "prob_away"):
            df[col] = df[col] / total.where(total > 0, 1.0)
        return df[PROB_COLS]
