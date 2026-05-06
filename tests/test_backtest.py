"""Backtest unit tests — no DB, no network."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from src.backtest.betting import edge, kelly_fraction, naive_market_odds, simulate_flat, simulate_kelly
from src.backtest.metrics import (
    brier_skill_score,
    calibration_bins,
    expected_calibration_error,
    max_drawdown,
    roi,
    sharpe,
)
from src.backtest.walk_forward import walk_forward
from src.models.poisson import PoissonPredictor

# ── Helpers ───────────────────────────────────────────────────────────────────

_T0 = datetime(2023, 8, 1, 15, 0, tzinfo=timezone.utc)


def _dt(days: int) -> datetime:
    return _T0 + timedelta(days=days)


def _fake_feature_df(n: int = 500, seed: int = 7) -> pd.DataFrame:
    """Minimal feature DataFrame accepted by PoissonPredictor."""
    rng = np.random.default_rng(seed)
    home_goals = rng.integers(0, 5, n)
    away_goals = rng.integers(0, 4, n)
    total = home_goals + away_goals
    result = np.where(home_goals > away_goals, "H", np.where(home_goals < away_goals, "A", "D"))
    return pd.DataFrame(
        {
            "match_id": np.arange(n),
            "kickoff_utc": [_dt(i) for i in range(n)],
            "league_id": 1,
            "season": "2023-24",
            "home_goals": home_goals.astype(float),
            "away_goals": away_goals.astype(float),
            "result": result,
            "over_25": (total > 2).astype(int),
            "btts": ((home_goals > 0) & (away_goals > 0)).astype(int),
            "total_goals": total,
            "home_attack": rng.uniform(0.7, 1.4, n),
            "away_defense": rng.uniform(0.7, 1.4, n),
            "away_attack": rng.uniform(0.6, 1.3, n),
            "home_defense": rng.uniform(0.6, 1.3, n),
        }
    )


# ── edge and kelly_fraction ───────────────────────────────────────────────────


def test_edge_positive() -> None:
    assert edge(0.6, 2.0) == pytest.approx(0.2)


def test_edge_negative() -> None:
    assert edge(0.4, 2.0) == pytest.approx(-0.2)


def test_kelly_positive_edge() -> None:
    # p=0.6, o=2.0: f* = (0.6*2 - 1)/(2 - 1) = 0.2/1 = 0.2
    assert kelly_fraction(0.6, 2.0) == pytest.approx(0.2)


def test_kelly_zero_when_negative_edge() -> None:
    assert kelly_fraction(0.3, 2.0) == 0.0


def test_kelly_zero_when_odds_lte_one() -> None:
    assert kelly_fraction(0.9, 1.0) == 0.0


def test_kelly_at_breakeven() -> None:
    # EV = 0 → f* = 0
    assert kelly_fraction(0.5, 2.0) == pytest.approx(0.0, abs=1e-9)


# ── simulate_flat ─────────────────────────────────────────────────────────────


def test_flat_no_bets_when_no_edge() -> None:
    prob = pd.Series([0.3, 0.3, 0.3])
    outcome = pd.Series([1, 0, 1])
    odds = pd.Series([2.0, 2.0, 2.0])  # EV = -0.4 for each
    df = simulate_flat(prob, outcome, odds, min_edge=0.02)
    assert (df["bet"] == 0).all()
    assert (df["pnl"] == 0).all()


def test_flat_win_pnl_correct() -> None:
    prob = pd.Series([0.6])
    outcome = pd.Series([1])
    odds = pd.Series([2.0])
    df = simulate_flat(prob, outcome, odds, stake=10.0, min_edge=0.0)
    assert df["pnl"].iloc[0] == pytest.approx(10.0)  # stake × (odds - 1)


def test_flat_loss_pnl_correct() -> None:
    prob = pd.Series([0.6])
    outcome = pd.Series([0])
    odds = pd.Series([2.0])
    df = simulate_flat(prob, outcome, odds, stake=10.0, min_edge=0.0)
    assert df["pnl"].iloc[0] == pytest.approx(-10.0)


def test_flat_cumulative_pnl_is_running_sum() -> None:
    prob = pd.Series([0.6, 0.6, 0.6])
    outcome = pd.Series([1, 0, 1])
    odds = pd.Series([2.0, 2.0, 2.0])
    df = simulate_flat(prob, outcome, odds, stake=1.0, min_edge=0.0)
    expected_cum = [1.0, 0.0, 1.0]
    for i, val in enumerate(expected_cum):
        assert df["cumulative_pnl"].iloc[i] == pytest.approx(val)


# ── simulate_kelly ────────────────────────────────────────────────────────────


def test_kelly_bankroll_increases_on_win() -> None:
    prob = pd.Series([0.7])
    outcome = pd.Series([1])
    odds = pd.Series([2.0])
    df = simulate_kelly(prob, outcome, odds, kelly_frac=1.0, min_edge=0.0, initial_bankroll=1000.0)
    assert df["bankroll"].iloc[0] > 1000.0


def test_kelly_bankroll_decreases_on_loss() -> None:
    prob = pd.Series([0.7])
    outcome = pd.Series([0])
    odds = pd.Series([2.0])
    df = simulate_kelly(prob, outcome, odds, kelly_frac=1.0, min_edge=0.0, initial_bankroll=1000.0)
    assert df["bankroll"].iloc[0] < 1000.0


def test_kelly_skips_below_min_edge() -> None:
    prob = pd.Series([0.4])
    outcome = pd.Series([1])
    odds = pd.Series([2.0])
    df = simulate_kelly(prob, outcome, odds, min_edge=0.1, initial_bankroll=500.0)
    assert df["bet"].iloc[0] == 0.0
    assert df["bankroll"].iloc[0] == pytest.approx(500.0)


# ── metrics ───────────────────────────────────────────────────────────────────


def test_roi_positive() -> None:
    pnl = pd.Series([10.0, -5.0, 8.0])
    staked = pd.Series([10.0, 10.0, 10.0])
    assert roi(pnl, staked) == pytest.approx(43.333, rel=1e-3)


def test_roi_zero_staked_returns_nan() -> None:
    assert math.isnan(roi(pd.Series([1.0]), pd.Series([0.0])))


def test_max_drawdown_no_decline_is_zero() -> None:
    eq = pd.Series([1000.0, 1100.0, 1200.0, 1300.0])
    assert max_drawdown(eq) == pytest.approx(0.0)


def test_max_drawdown_calculated_correctly() -> None:
    eq = pd.Series([1000.0, 800.0, 600.0, 700.0])
    # Peak=1000, trough=600 → dd = (600-1000)/1000 = -0.4
    assert max_drawdown(eq) == pytest.approx(-0.4)


def test_brier_skill_score_perfect() -> None:
    y = np.array([1, 0, 1, 0], dtype=float)
    assert brier_skill_score(y, y) == pytest.approx(1.0)


def test_brier_skill_score_base_rate_is_zero() -> None:
    y = np.array([1, 0, 1, 0], dtype=float)
    base = np.full(4, y.mean())
    assert brier_skill_score(y, base) == pytest.approx(0.0, abs=1e-9)


def test_brier_skill_score_worse_than_baseline_is_negative() -> None:
    y = np.array([1, 1, 1, 0], dtype=float)
    # Predict exactly the wrong probabilities
    p = 1.0 - y
    assert brier_skill_score(y, p) < 0.0


def test_calibration_bins_counts_sum_to_n() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200).astype(float)
    p = rng.uniform(0, 1, 200)
    df = calibration_bins(y, p, n_bins=10)
    assert df["count"].sum() == 200


def test_ece_perfect_calibration_near_zero() -> None:
    # Perfect calibration: prob = fraction positive in each bin
    n = 1000
    rng = np.random.default_rng(42)
    p = rng.uniform(0, 1, n)
    y = (rng.uniform(0, 1, n) < p).astype(float)
    ece = expected_calibration_error(y, p)
    assert ece < 0.05  # not exactly 0 due to sampling noise


# ── naive_market_odds ─────────────────────────────────────────────────────────


def test_naive_odds_structure() -> None:
    df = _fake_feature_df()
    odds = naive_market_odds(df, overround=0.0, n_rows=5)
    assert len(odds) == 5
    for col in ("odds_home", "odds_draw", "odds_away", "odds_over_25", "odds_btts"):
        assert col in odds.columns
        assert (odds[col] > 1.0).all()


def test_naive_odds_with_overround_lower_than_fair() -> None:
    df = _fake_feature_df()
    fair = naive_market_odds(df, overround=0.0)
    marg = naive_market_odds(df, overround=0.05)
    # With overround, odds are lower (bookmaker takes a cut)
    assert (marg["odds_home"] < fair["odds_home"]).all()


# ── walk_forward ──────────────────────────────────────────────────────────────


def test_walk_forward_window_count() -> None:
    df = _fake_feature_df(n=500)
    preds, metrics = walk_forward(df, PoissonPredictor, min_train=300, step=100, verbose=False)
    # Windows: start=300,400  → 2 windows, each 100 rows
    assert len(metrics) == 2
    assert len(preds) == 200


def test_walk_forward_no_leakage() -> None:
    """Every prediction row's kickoff must be after the training window ends."""
    df = _fake_feature_df(n=500)
    done = df[df["result"].notna()].sort_values("kickoff_utc").reset_index(drop=True)
    preds, metrics = walk_forward(done, PoissonPredictor, min_train=300, step=100, verbose=False)
    # The 300th row is the first test row; its kickoff must be >= the 299th training row
    cutoff = done.iloc[299]["kickoff_utc"]
    assert (preds["kickoff_utc"] >= cutoff).all()


def test_walk_forward_too_few_rows_raises() -> None:
    df = _fake_feature_df(n=50)
    with pytest.raises(ValueError, match="at least"):
        walk_forward(df, PoissonPredictor, min_train=300, step=100, verbose=False)


def test_walk_forward_prob_columns_present() -> None:
    df = _fake_feature_df(n=500)
    preds, _ = walk_forward(df, PoissonPredictor, min_train=300, step=100, verbose=False)
    for col in ("prob_home", "prob_draw", "prob_away", "prob_over_25", "prob_btts"):
        assert col in preds.columns
        assert (preds[col] >= 0).all()
        assert (preds[col] <= 1).all()
