"""Build feature parquets for every league-season present in the database.

Usage:
    uv run python scripts/build_all_features.py
    uv run python scripts/build_all_features.py --min-matches 50
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import func, select

from config.settings import settings
from src.data.storage.database import get_session
from src.data.storage.models import League, Match
from src.features.builder import FeatureBuilder
from src.features.loader import load_league_matches
from src.features.store import save_features


def main() -> None:
    parser = argparse.ArgumentParser(description="Build feature datasets for all DB league-seasons")
    parser.add_argument(
        "--min-matches", type=int, default=30,
        help="Skip league-seasons with fewer than this many matches",
    )
    args = parser.parse_args()

    settings.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Discover all (league_code, season) pairs with enough matches
    with get_session() as session:
        rows = session.execute(
            select(League.code, Match.season, func.count(Match.id).label("n"))
            .join(Match, Match.league_id == League.id)
            .group_by(League.code, Match.season)
            .having(func.count(Match.id) >= args.min_matches)
            .order_by(League.code, Match.season)
        ).all()

    if not rows:
        print("No league-seasons found. Run fetch_all.py first.")
        sys.exit(1)

    print(f"Found {len(rows)} league-season(s) with >= {args.min_matches} matches.\n")

    for league_code, season, n_matches in rows:
        print(f"{league_code} {season}  ({n_matches} matches)", end=" ... ", flush=True)

        with get_session() as session:
            league = session.execute(
                select(League).where(League.code == league_code)
            ).scalar_one()
            matches = load_league_matches(session, int(league.id), season)  # type: ignore[arg-type]

        if not matches:
            print("no rows returned, skipping")
            continue

        df = FeatureBuilder().build(matches)
        completed = int(df["result"].notna().sum()) if "result" in df.columns else 0
        path = save_features(df, str(league_code), str(season))
        print(f"{completed} completed  {len(df.columns)} cols  -> {path.name}")

    print("\nDone.")


if __name__ == "__main__":
    main()
