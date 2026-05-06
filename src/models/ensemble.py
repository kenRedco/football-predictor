"""Weighted ensemble of BasePredictor instances.

Probabilities are a weighted average; 1X2 is then re-normalised to sum to 1.
Default is equal weights across all child predictors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.base import BasePredictor
from src.models.features_config import PROB_COLS


class EnsemblePredictor(BasePredictor):
    def __init__(
        self,
        predictors: list[BasePredictor],
        weights: list[float] | None = None,
    ) -> None:
        if not predictors:
            raise ValueError("Provide at least one predictor")
        self._predictors = predictors
        raw = np.array(weights if weights is not None else [1.0] * len(predictors), dtype=float)
        if (raw < 0).any():
            raise ValueError("Weights must be non-negative")
        self._weights = raw / raw.sum()

    def fit(self, df: pd.DataFrame) -> "EnsemblePredictor":
        for p in self._predictors:
            p.fit(df)
        return self

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        combined = np.zeros((len(df), len(PROB_COLS)))
        for predictor, w in zip(self._predictors, self._weights):
            proba = predictor.predict_proba(df)[PROB_COLS].to_numpy()
            combined += w * proba
        result = pd.DataFrame(combined, columns=PROB_COLS, index=df.index)
        return self._enforce_prob_cols(result)
