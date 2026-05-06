"""Walk-forward backtest with calibration analysis and betting simulation.

Usage:
    # All leagues/seasons in data/processed/
    uv run python scripts/backtest.py

    # Single league-season
    uv run python scripts/backtest.py EPL 2024-25

    # Tune parameters
    uv run python scripts/backtest.py --min-train 400 --step 50 --model gb

    # Aggressive betting simulation
    uv run python scripts/backtest.py --kelly-frac 0.5 --min-edge 0.02
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from config.settings import settings
from src.backtest.betting import naive_market_odds, simulate_kelly
from src.backtest.report import (
    print_betting_summary,
    print_calibration,
    print_walk_forward_summary,
)
from src.backtest.walk_forward import walk_forward
from src.models.ensemble import EnsemblePredictor
from src.models.gradient_boosting import GBPredictor
from src.models.poisson import PoissonPredictor


def _load(processed_dir: Path, league_code: str | None, season: str | None) -> pd.DataFrame:
    if league_code and season:
        slug = f"{league_code}_{season.replace('-', '_')}"
        p = processed_dir / f"features_{slug}.parquet"
        if not p.exists():
            print(f"Feature file not found: {p}")
            sys.exit(1)
        return pd.read_parquet(p)

    paths = sorted(processed_dir.glob("features_*.parquet"))
    if not paths:
        print(f"No feature parquets found in {processed_dir}. Run build_all_features.py first.")
        sys.exit(1)
    return pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-forward backtest")
    parser.add_argument("league_code", nargs="?", help="e.g. EPL  (omit for all)")
    parser.add_argument("season", nargs="?", help="e.g. 2024-25  (omit for all)")
    parser.add_argument("--min-train", type=int, default=300)
    parser.add_argument("--step", type=int, default=100)
    parser.add_argument(
        "--model", choices=["poisson", "gb", "ensemble"], default="ensemble",
        help="Model to backtest",
    )
    parser.add_argument("--kelly-frac", type=float, default=0.25, help="Fractional Kelly multiplier")
    parser.add_argument("--min-edge", type=float, default=0.03, help="Minimum edge to place a bet")
    parser.add_argument("--overround", type=float, default=0.05, help="Simulated bookmaker margin")
    args = parser.parse_args()

    df = _load(settings.PROCESSED_DIR, args.league_code, args.season)
    done = df[df["result"].notna()].sort_values("kickoff_utc").reset_index(drop=True)
    n_leagues = done["league_id"].nunique() if "league_id" in done.columns else "?"
    print(
        f"Loaded {len(done)} completed matches  "
        f"({n_leagues} league-season(s))  "
        f"min_train={args.min_train}  step={args.step}  model={args.model}"
    )

    # ── Model factory ─────────────────────────────────────────────────────────
    def factory():
        if args.model == "poisson":
            return PoissonPredictor()
        if args.model == "gb":
            return GBPredictor(n_estimators=100)
        return EnsemblePredictor(
            [PoissonPredictor(), GBPredictor(n_estimators=100)],
            weights=[0.4, 0.6],
        )

    # ── Walk-forward ──────────────────────────────────────────────────────────
    print("\nRunning walk-forward ...")
    preds, win_metrics = walk_forward(done, factory, min_train=args.min_train, step=args.step)
    print_walk_forward_summary(win_metrics)

    # ── Calibration ───────────────────────────────────────────────────────────
    print_calibration(
        (preds["result"] == "H").astype(int).to_numpy(),
        preds["prob_home"].to_numpy(),
        "Home win",
    )
    print_calibration(
        (preds["result"] == "D").astype(int).to_numpy(),
        preds["prob_draw"].to_numpy(),
        "Draw",
    )
    print_calibration(
        preds["over_25"].astype(int).to_numpy(),
        preds["prob_over_25"].to_numpy(),
        "Over 2.5",
    )
    print_calibration(
        preds["btts"].astype(int).to_numpy(),
        preds["prob_btts"].to_numpy(),
        "BTTS",
    )

    # ── Betting simulation against naive market ───────────────────────────────
    train_ref = done.iloc[: args.min_train]
    odds = naive_market_odds(train_ref, overround=args.overround, n_rows=len(preds))

    print(f"\nNaive market odds (overround={args.overround*100:.0f}%): "
          f"home={odds['odds_home'].iloc[0]:.3f}  "
          f"draw={odds['odds_draw'].iloc[0]:.3f}  "
          f"away={odds['odds_away'].iloc[0]:.3f}  "
          f"o/u={odds['odds_over_25'].iloc[0]:.3f}  "
          f"btts={odds['odds_btts'].iloc[0]:.3f}")

    for label, prob_col, outcome_col, odds_col in [
        ("Home 1X2",  "prob_home",   (preds["result"] == "H").astype(int), "odds_home"),
        ("Draw 1X2",  "prob_draw",   (preds["result"] == "D").astype(int), "odds_draw"),
        ("Away 1X2",  "prob_away",   (preds["result"] == "A").astype(int), "odds_away"),
        ("Over 2.5",  "prob_over_25", preds["over_25"].astype(int),         "odds_over_25"),
        ("BTTS",      "prob_btts",   preds["btts"].astype(int),             "odds_btts"),
    ]:
        bet_df = simulate_kelly(
            preds[prob_col],
            outcome_col.reset_index(drop=True),
            odds[odds_col],
            kelly_frac=args.kelly_frac,
            min_edge=args.min_edge,
        )
        print_betting_summary(bet_df, label=label)


if __name__ == "__main__":
    main()
