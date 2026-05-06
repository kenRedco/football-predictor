"""CLI: ingest one competition season from football-data.org.

Usage:
    uv run python scripts/fetch_season.py EPL 2024
    uv run python scripts/fetch_season.py LALIGA 2023
"""
import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select

from scripts.init_db import init_db
from scripts.seed_leagues import main as seed_leagues
from src.data.pipeline import ingest_fd_season
from src.data.storage.database import get_session
from src.data.storage.models import League

# football-data.org competition codes
_FD_CODES: dict[str, str] = {
    "EPL": "PL",
    "LALIGA": "PD",
    "SERIEA": "SA",
    "BUNDESLIGA": "BL1",
    "LIGUE1": "FL1",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch a season from football-data.org")
    parser.add_argument(
        "competition",
        choices=list(_FD_CODES.keys()),
        help="League code (EPL, LALIGA, SERIEA, BUNDESLIGA, LIGUE1)",
    )
    parser.add_argument(
        "season",
        type=int,
        help="Season start year (e.g. 2024 for the 2024-25 season)",
    )
    args = parser.parse_args()

    # Ensure DB + leagues exist
    init_db()
    seed_leagues()

    fd_code = _FD_CODES[args.competition]

    with get_session() as session:
        league = session.execute(
            select(League).where(League.code == args.competition)
        ).scalar_one_or_none()

        if league is None:
            print(f"League {args.competition} not found after seeding — check leagues.yaml.")
            sys.exit(1)

        print(f"Ingesting {league.name} {args.season}/{str(args.season + 1)[-2:]} ...")
        stats = asyncio.run(ingest_fd_season(session, league, fd_code, args.season))

    print(f"Done — teams: {stats['teams']}, matches: {stats['matches']}, skipped: {stats['skipped']}")


if __name__ == "__main__":
    main()
