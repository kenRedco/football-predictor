"""Train Poisson + XGBoost ensemble and evaluate on held-out test matches.

Single league-season (backward-compatible):
    uv run python scripts/train_model.py EPL 2024-25

All feature files in the processed directory:
    uv run python scripts/train_model.py --all

Explicit list of parquet files:
    uv run python scripts/train_model.py --files data/processed/features_EPL_2024_25.parquet \\
        data/processed/features_LALIGA_2024_25.parquet

The test split is taken from the *tail* of each file independently so every
league-season contributes proportionally.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from config.settings import settings
from src.features.store import load_features
from src.models.ensemble import EnsemblePredictor
from src.models.evaluation import evaluate, print_metrics
from src.models.gradient_boosting import GBPredictor
from src.models.poisson import PoissonPredictor

_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def _load_parquets(paths: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train_df, test_df) by splitting each file at tail and concatenating."""
    trains, tests = [], []
    for p in paths:
        df = pd.read_parquet(p)
        done = df[df["result"].notna()].copy().reset_index(drop=True)
        if len(done) < 10:
            print(f"  [skip] {p.name}: only {len(done)} completed matches")
            continue
        split = int(len(done) * (1 - args.test_frac))
        trains.append(done.iloc[:split])
        tests.append(done.iloc[split:])
        print(f"  {p.name}: {split} train + {len(done) - split} test")
    return pd.concat(trains, ignore_index=True), pd.concat(tests, ignore_index=True)


# expose args to _load_parquets via module-level — set in main()
args: argparse.Namespace


def main() -> None:
    global args
    parser = argparse.ArgumentParser(description="Train prediction models")

    src_group = parser.add_mutually_exclusive_group()
    src_group.add_argument("--all", action="store_true", help="Load every parquet in PROCESSED_DIR")
    src_group.add_argument("--files", nargs="+", metavar="PATH", help="Explicit parquet paths")

    parser.add_argument(
        "league_code", nargs="?",
        help="League code for single-file mode, e.g. EPL",
    )
    parser.add_argument(
        "season", nargs="?",
        help="Season for single-file mode, e.g. 2024-25",
    )
    parser.add_argument("--test-frac", type=float, default=0.2)
    parser.add_argument("--output", default=None, help="Override output .joblib path")
    args = parser.parse_args()

    # ── Resolve feature file list ─────────────────────────────────────────────
    if args.all:
        paths = sorted(settings.PROCESSED_DIR.glob("features_*.parquet"))
        if not paths:
            print(f"No feature parquets found in {settings.PROCESSED_DIR}. Run build_all_features.py first.")
            sys.exit(1)
        label = "all"
    elif args.files:
        paths = [Path(f) for f in args.files]
        label = "+".join(p.stem for p in paths[:2]) + ("..." if len(paths) > 2 else "")
    elif args.league_code and args.season:
        try:
            df_single = load_features(args.league_code, args.season)
        except FileNotFoundError:
            print(
                f"Feature file not found for {args.league_code} {args.season}.\n"
                "Run: python scripts/build_features.py <league_code> <season>"
            )
            sys.exit(1)
        paths = []
        label = f"{args.league_code}_{args.season}"
        # Short-circuit: handle single-file inline to reuse old path
        done = df_single[df_single["result"].notna()].copy().reset_index(drop=True)
        split = int(len(done) * (1 - args.test_frac))
        train, test = done.iloc[:split], done.iloc[split:]
        print(f"  {args.league_code} {args.season}: {split} train + {len(done)-split} test")
    else:
        parser.print_help()
        sys.exit(1)

    if paths:
        print(f"Loading {len(paths)} feature file(s):")
        train, test = _load_parquets(paths)

    if len(train) < 40:
        print(f"Only {len(train)} training rows — need at least 40.")
        sys.exit(1)

    print(f"\nTrain: {len(train)} rows  |  Test: {len(test)} rows")
    print(f"League-seasons: {sorted(train.groupby(['league_id','season']).size().index.tolist())}\n")

    # ── Train ─────────────────────────────────────────────────────────────────
    poisson = PoissonPredictor().fit(train)
    gb = GBPredictor().fit(train)
    ensemble = EnsemblePredictor([poisson, gb], weights=[0.4, 0.6])

    # ── Evaluate ──────────────────────────────────────────────────────────────
    for name, model in [("Poisson", poisson), ("XGBoost", gb), ("Ensemble", ensemble)]:
        probs = model.predict_proba(test)
        m = evaluate(test, probs)
        print_metrics(m, label=name)
        print()

    # ── Feature importances ───────────────────────────────────────────────────
    print("Top 10 XGBoost features:")
    print(gb.feature_importances().head(10).to_string(index=False))
    print()

    # ── Save ──────────────────────────────────────────────────────────────────
    out = Path(args.output) if args.output else _MODELS_DIR / f"ensemble_{label.replace('-','_')}.joblib"
    ensemble.save(out)
    print(f"Model saved: {out}")


if __name__ == "__main__":
    main()
