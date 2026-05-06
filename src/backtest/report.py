"""Console report formatter for backtest results."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.metrics import (
    brier_skill_score,
    calibration_bins,
    expected_calibration_error,
    max_drawdown,
    roi,
)


def print_walk_forward_summary(window_metrics: list[dict]) -> None:
    df = pd.DataFrame(window_metrics)

    mid = len(df) // 2
    rps_early = df.iloc[:mid]["1x2_rps"].mean()
    rps_late = df.iloc[mid:]["1x2_rps"].mean()
    trend = "improving" if rps_late < rps_early else "stable/declining"

    print("\n=== Walk-Forward Summary ===")
    print(f"  Windows        : {len(df)}")
    print(f"  Rows predicted : {df['test_size'].sum()}")
    print(f"  Period         : {df['kickoff_min'].min()} .. {df['kickoff_max'].max()}")
    print(f"  1X2  RPS       : {df['1x2_rps'].mean():.4f} ± {df['1x2_rps'].std():.4f}")
    print(f"  1X2  Accuracy  : {df['1x2_accuracy'].mean():.3f}")
    print(f"  O/U  Brier     : {df['ou25_brier'].mean():.4f}")
    if "ou25_auc" in df.columns:
        print(f"  O/U  AUC       : {df['ou25_auc'].mean():.4f}")
    print(f"  BTTS Brier     : {df['btts_brier'].mean():.4f}")
    if "btts_auc" in df.columns:
        print(f"  BTTS AUC       : {df['btts_auc'].mean():.4f}")
    print(f"  RPS trend      : {rps_early:.4f} (early) -> {rps_late:.4f} (late)  [{trend}]")


def print_calibration(y_true: np.ndarray, y_prob: np.ndarray, label: str) -> None:
    ece = expected_calibration_error(y_true, y_prob)
    bss = brier_skill_score(y_true, y_prob)
    df = calibration_bins(y_true, y_prob)

    print(f"\n--- {label}  ECE={ece:.4f}  BSS={bss:+.4f} ---")
    print(f"  {'Range':<14} {'N':>5}  {'Pred':>6}  {'Actual':>7}  {'Diff':>6}")
    for _, r in df.iterrows():
        diff = r["mean_pred"] - r["frac_pos"]
        bar = "#" * int(abs(diff) * 40)
        sign = "+" if diff > 0 else "-"
        print(
            f"  [{r['bin_low']:.2f},{r['bin_high']:.2f})  "
            f"{int(r['count']):>5}  {r['mean_pred']:>6.3f}  {r['frac_pos']:>7.3f}  "
            f"{sign}{abs(diff):.3f} {bar}"
        )


def print_betting_summary(bet_df: pd.DataFrame, label: str = "") -> None:
    active = bet_df[bet_df["bet"] > 0]
    if active.empty:
        print(f"\n--- Betting: {label} — no bets placed (raise --min-edge?) ---")
        return

    n_bets = len(active)
    n_win = int((active["outcome"] == 1).sum())
    roi_val = roi(bet_df["pnl"], bet_df["bet"])
    avg_odds = float(active["odds"].mean())
    avg_ev = float(active["ev"].mean())

    print(f"\n--- Betting: {label} ---")
    print(f"  Bets / wins    : {n_bets} / {n_win} ({n_win/n_bets*100:.1f}%)")
    print(f"  Avg odds       : {avg_odds:.3f}")
    print(f"  Avg edge       : {avg_ev*100:+.2f}%")
    print(f"  ROI            : {roi_val:+.2f}%")

    if "bankroll" in bet_df.columns:
        dd = max_drawdown(bet_df["bankroll"])
        final = float(bet_df["bankroll"].iloc[-1])
        print(f"  Max drawdown   : {dd*100:.1f}%")
        print(f"  Final bankroll : {final:.2f}")
