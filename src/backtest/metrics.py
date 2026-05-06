"""Betting and calibration performance metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd


def roi(pnl: pd.Series, staked: pd.Series) -> float:
    """Return on investment as a percentage."""
    total = float(staked.sum())
    return float(pnl.sum() / total * 100.0) if total > 0 else float("nan")


def yield_pct(pnl: pd.Series, n_bets: int) -> float:
    """Average PnL per bet (yield per unit staked when flat-betting)."""
    return float(pnl.sum() / n_bets) if n_bets > 0 else float("nan")


def sharpe(returns: pd.Series, periods_per_year: float = 365.0) -> float:
    """Annualised Sharpe ratio of per-bet returns."""
    if len(returns) < 2 or returns.std() == 0:
        return float("nan")
    return float(returns.mean() / returns.std() * np.sqrt(periods_per_year))


def max_drawdown(equity_curve: pd.Series) -> float:
    """Worst peak-to-trough decline as a fraction of peak equity."""
    peak = equity_curve.cummax()
    dd = (equity_curve - peak) / peak.where(peak > 0, 1.0)
    return float(dd.min())


def calibration_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Group predictions into equal-width bins; return mean pred vs frac positive."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(y_prob, edges[1:-1])  # 0 … n_bins-1
    rows: list[dict[str, float | int]] = []
    for i in range(n_bins):
        mask = idx == i
        if mask.sum() == 0:
            continue
        rows.append(
            {
                "bin_low": float(edges[i]),
                "bin_high": float(edges[i + 1]),
                "count": int(mask.sum()),
                "mean_pred": float(y_prob[mask].mean()),
                "frac_pos": float(y_true[mask].mean()),
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """ECE: sample-weighted mean |mean_pred − frac_pos| across bins."""
    df = calibration_bins(y_true, y_prob, n_bins)
    if df.empty:
        return float("nan")
    w = df["count"] / df["count"].sum()
    return float((w * (df["mean_pred"] - df["frac_pos"]).abs()).sum())


def brier_skill_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """BSS = 1 − Brier/Brier_naive. >0 means better than base-rate forecast."""
    brier = float(np.mean((y_prob - y_true) ** 2))
    base = float(y_true.mean())
    brier_naive = base * (1.0 - base)
    return float(1.0 - brier / brier_naive) if brier_naive > 0 else float("nan")
