"""XGBoost-based prediction model.

Three independent classifiers:
  - 1X2:  3-class (H=0, D=1, A=2)
  - O/U:  binary (0=under 2.5, 1=over 2.5)
  - BTTS: binary (0=no, 1=yes)

XGBoost handles NaN natively (missing-value aware splits).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.models.base import BasePredictor
from src.models.features_config import PROB_COLS, feature_cols

_RESULT_ENC: dict[str, int] = {"H": 0, "D": 1, "A": 2}

_XGB_DEFAULTS: dict[str, Any] = dict(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    random_state=42,
    n_jobs=-1,
    verbosity=0,
)


def _make_binary(**kw: Any) -> XGBClassifier:
    return XGBClassifier(objective="binary:logistic", eval_metric="logloss", **{**_XGB_DEFAULTS, **kw})


def _make_multiclass(**kw: Any) -> XGBClassifier:
    return XGBClassifier(objective="multi:softprob", eval_metric="mlogloss", **{**_XGB_DEFAULTS, **kw})


class GBPredictor(BasePredictor):
    """Gradient-boosting predictor using XGBoost for all three markets."""

    def __init__(self, **xgb_overrides: Any) -> None:
        self._clf_1x2 = _make_multiclass(**xgb_overrides)
        self._clf_ou25 = _make_binary(**xgb_overrides)
        self._clf_btts = _make_binary(**xgb_overrides)
        self._feature_cols: list[str] = []

    def fit(self, df: pd.DataFrame) -> "GBPredictor":
        done = df[df["result"].notna()].copy()
        if len(done) < 20:
            raise ValueError(f"Need at least 20 completed matches, got {len(done)}")

        self._feature_cols = feature_cols(done)
        X = self._to_matrix(done)

        y_1x2 = done["result"].map(_RESULT_ENC).astype(int).to_numpy()
        y_ou25 = done["over_25"].astype(int).to_numpy()
        y_btts = done["btts"].astype(int).to_numpy()

        self._clf_1x2.fit(X, y_1x2)
        self._clf_ou25.fit(X, y_ou25)
        self._clf_btts.fit(X, y_btts)
        return self

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._feature_cols:
            raise RuntimeError("Call fit() before predict_proba()")
        X = self._to_matrix(df)
        p_1x2 = self._clf_1x2.predict_proba(X)     # (n, 3): H, D, A
        p_ou25 = self._clf_ou25.predict_proba(X)[:, 1]
        p_btts = self._clf_btts.predict_proba(X)[:, 1]
        result = pd.DataFrame(
            {
                "prob_home": p_1x2[:, 0],
                "prob_draw": p_1x2[:, 1],
                "prob_away": p_1x2[:, 2],
                "prob_over_25": p_ou25,
                "prob_btts": p_btts,
            },
            index=df.index,
        )
        return self._enforce_prob_cols(result)

    def feature_importances(self) -> pd.DataFrame:
        """Return mean feature importance across all three classifiers."""
        imp = np.mean(
            [
                self._clf_1x2.feature_importances_,
                self._clf_ou25.feature_importances_,
                self._clf_btts.feature_importances_,
            ],
            axis=0,
        )
        return (
            pd.DataFrame({"feature": self._feature_cols, "importance": imp})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    def _to_matrix(self, df: pd.DataFrame) -> np.ndarray:
        cols = [c for c in self._feature_cols if c in df.columns]
        return df[cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
