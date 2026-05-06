"""Evaluation metrics for probabilistic football predictions.

All functions accept a completed-matches DataFrame (must have 'result',
'over_25', 'btts' columns) and a predictions DataFrame with PROB_COLS.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from src.models.features_config import PROB_COLS

_RESULT_MAP = {"H": 0, "D": 1, "A": 2}


def evaluate(actuals: pd.DataFrame, probs: pd.DataFrame) -> dict[str, float]:
    """Return a flat dict of evaluation metrics for all three markets.

    Args:
        actuals: DataFrame with columns 'result' (H/D/A), 'over_25', 'btts'.
        probs:   DataFrame with PROB_COLS columns, same index as actuals.
    """
    y_result = actuals["result"].map(_RESULT_MAP).astype(int)
    y_ou = actuals["over_25"].astype(int)
    y_btts = actuals["btts"].astype(int)

    p = probs[PROB_COLS]
    p_1x2 = p[["prob_home", "prob_draw", "prob_away"]].to_numpy()
    p_ou = p["prob_over_25"].to_numpy()
    p_btts = p["prob_btts"].to_numpy()

    # 1X2 one-hot
    oh = np.eye(3)[y_result.to_numpy()]

    metrics: dict[str, float] = {}

    # ── 1X2 ──────────────────────────────────────────────────────────────────
    metrics["1x2_rps"] = float(_rps(oh, p_1x2))
    metrics["1x2_brier"] = float(np.mean(np.sum((p_1x2 - oh) ** 2, axis=1)))
    metrics["1x2_log_loss"] = float(log_loss(oh, np.clip(p_1x2, 1e-7, 1 - 1e-7)))
    pred_labels = np.argmax(p_1x2, axis=1)
    metrics["1x2_accuracy"] = float(np.mean(pred_labels == y_result.to_numpy()))

    # ── Over/Under 2.5 ────────────────────────────────────────────────────────
    metrics["ou25_brier"] = float(brier_score_loss(y_ou, p_ou))
    metrics["ou25_log_loss"] = float(log_loss(y_ou, np.clip(p_ou, 1e-7, 1 - 1e-7)))
    if len(np.unique(y_ou)) > 1:
        metrics["ou25_auc"] = float(roc_auc_score(y_ou, p_ou))

    # ── BTTS ──────────────────────────────────────────────────────────────────
    metrics["btts_brier"] = float(brier_score_loss(y_btts, p_btts))
    metrics["btts_log_loss"] = float(log_loss(y_btts, np.clip(p_btts, 1e-7, 1 - 1e-7)))
    if len(np.unique(y_btts)) > 1:
        metrics["btts_auc"] = float(roc_auc_score(y_btts, p_btts))

    return metrics


def print_metrics(metrics: dict[str, float], label: str = "") -> None:
    header = f"=== {label} ===" if label else "=== Metrics ==="
    print(header)
    print(f"  1X2   RPS      {metrics.get('1x2_rps', float('nan')):.4f}  (lower better)")
    print(f"  1X2   Accuracy {metrics.get('1x2_accuracy', float('nan')):.3f}")
    print(f"  1X2   Log-loss {metrics.get('1x2_log_loss', float('nan')):.4f}")
    print(f"  O/U   Brier    {metrics.get('ou25_brier', float('nan')):.4f}")
    print(f"  O/U   AUC      {metrics.get('ou25_auc', float('nan')):.4f}")
    print(f"  BTTS  Brier    {metrics.get('btts_brier', float('nan')):.4f}")
    print(f"  BTTS  AUC      {metrics.get('btts_auc', float('nan')):.4f}")


def _rps(y_true_oh: np.ndarray, y_pred: np.ndarray) -> float:
    """Ranked Probability Score — mean across matches, normalised by n_classes-1."""
    cum_pred = np.cumsum(y_pred, axis=1)[:, :-1]
    cum_true = np.cumsum(y_true_oh, axis=1)[:, :-1]
    return float(np.mean(np.sum((cum_pred - cum_true) ** 2, axis=1)) / (y_pred.shape[1] - 1))
