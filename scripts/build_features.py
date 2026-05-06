"""CLI: build and cache feature dataset for one league season.

Usage:
    uv run python scripts/build_features.py EPL 2024-25
    uv run python scripts/build_features.py LALIGA 2023-24
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select

from config.settings import settings
from src.data.storage.database import get_session
from src.data.storage.models import League
from src.features.builder import FeatureBuilder
from src.features.loader import load_league_matches
from src.features.store import save_features


def main() -> None:
    parser = argparse.ArgumentParser(description="Build feature dataset from DB")
    parser.add_argument("league_code", help="League code, e.g. EPL")
    parser.add_argument("season", help="Season string, e.g. 2024-25")
    args = parser.parse_args()

    with get_session() as session:
        league = session.execute(
            select(League).where(League.code == args.league_code)
        ).scalar_one_or_none()

        if league is None:
            print(f"League '{args.league_code}' not found. Run scripts/seed_leagues.py first.")
            sys.exit(1)

        matches = load_league_matches(session, int(league.id), args.season)  # type: ignore[arg-type]

    if not matches:
        print(f"No matches found for {args.league_code} {args.season}.")
        sys.exit(1)

    print(f"Loaded {len(matches)} matches — building features ...")
    df = FeatureBuilder().build(matches)

    completed = df["result"].notna().sum() if "result" in df.columns else 0
    print(f"  rows: {len(df)}  completed: {completed}  columns: {len(df.columns)}")

    settings.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = save_features(df, args.league_code, args.season)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
