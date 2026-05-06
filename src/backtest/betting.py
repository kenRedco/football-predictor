"""Betting simulation utilities.

Supports flat-stake and fractional-Kelly staking against supplied decimal odds.

For the walk-forward backtest we generate a 'naive market' by converting the
historical base rates from the training split into constant decimal odds with
a configurable overround.  This lets us measure model discrimination without
real bookmaker odds; replace the odds DataFrame with actual closing lines when
those are available in the DB.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ── Core math ─────────────────────────────────────────────────────────────────


def edge(prob: float, decimal_odds: float) -> float:
    """EV per unit staked: prob × odds − 1."""
    return prob * decimal_odds - 1.0


def kelly_fraction(prob: float, decimal_odds: float) -> float:
    """Full Kelly criterion: f* = (p·o − 1) / (o − 1).  Returns 0 if no edge."""
    b = decimal_odds - 1.0
    if b <= 0.0:
        return 0.0
    return max(0.0, (prob * decimal_odds - 1.0) / b)


# ── Odds generation ───────────────────────────────────────────────────────────


def naive_market_odds(
    train: pd.DataFrame,
    overround: float = 0.05,
    n_rows: int = 1,
) -> pd.DataFrame:
    """Build constant odds from training-set base rates + overround.

    Produces one row per match (all rows identical) so our model can have
    edge on matches it identifies as above/below the historical average.
    Swap this for real closing lines when they are available.
    """

    def _odds(rate: float) -> float:
        return 1.0 / (rate * (1.0 + overround)) if rate > 0.01 else 999.0

    home_r = (train["result"] == "H").mean()
    draw_r = (train["result"] == "D").mean()
    away_r = (train["result"] == "A").mean()
    ou_r = train["over_25"].mean()
    btts_r = train["btts"].mean()

    return pd.DataFrame(
        {
            "odds_home": [_odds(home_r)] * n_rows,
            "odds_draw": [_odds(draw_r)] * n_rows,
            "odds_away": [_odds(away_r)] * n_rows,
            "odds_over_25": [_odds(ou_r)] * n_rows,
            "odds_btts": [_odds(btts_r)] * n_rows,
        }
    )


# ── Staking simulations ───────────────────────────────────────────────────────


def simulate_flat(
    prob: pd.Series,
    outcome: pd.Series,
    odds: pd.Series,
    stake: float = 1.0,
    min_edge: float = 0.02,
) -> pd.DataFrame:
    """Flat-stake betting: `stake` on each bet where edge ≥ min_edge."""
    ev = prob * odds - 1.0
    bet = np.where(ev >= min_edge, stake, 0.0)
    pnl = np.where(bet > 0, np.where(outcome == 1, bet * (odds - 1), -bet), 0.0)
    return pd.DataFrame(
        {
            "prob": prob.values,
            "odds": odds.values,
            "ev": ev.values,
            "bet": bet,
            "outcome": outcome.values,
            "pnl": pnl,
            "cumulative_pnl": np.cumsum(pnl),
        }
    )


def simulate_kelly(
    prob: pd.Series,
    outcome: pd.Series,
    odds: pd.Series,
    kelly_frac: float = 0.25,
    min_edge: float = 0.02,
    initial_bankroll: float = 1000.0,
    max_bet_fraction: float = 0.05,
) -> pd.DataFrame:
    """Fractional-Kelly betting with running bankroll.

    Args:
        max_bet_fraction: Hard cap — bet never exceeds this fraction of current
                          bankroll regardless of Kelly suggestion.  Prevents
                          explosive compounding against artificially wide odds.
    """
    bankroll = initial_bankroll
    rows: list[dict[str, float]] = []

    for p, o, y in zip(prob.to_numpy(), odds.to_numpy(), outcome.to_numpy()):
        ev_val = float(p * o - 1.0)
        if ev_val < min_edge:
            rows.append({"prob": p, "odds": o, "ev": ev_val, "bet": 0.0,
                         "outcome": y, "pnl": 0.0, "bankroll": bankroll})
            continue

        f = min(kelly_frac * kelly_fraction(float(p), float(o)), max_bet_fraction)
        bet = f * bankroll
        pnl = bet * (o - 1.0) if y == 1 else -bet
        bankroll += pnl
        rows.append({"prob": p, "odds": o, "ev": ev_val, "bet": bet,
                     "outcome": y, "pnl": pnl, "bankroll": bankroll})

    df = pd.DataFrame(rows)
    df["cumulative_pnl"] = df["pnl"].cumsum()
    return df
