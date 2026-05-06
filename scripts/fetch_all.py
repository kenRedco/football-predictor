"""Batch-fetch all five European leagues across multiple seasons.

Usage:
    uv run python scripts/fetch_all.py                      # 2022, 2023, 2024
    uv run python scripts/fetch_all.py --seasons 2023 2024  # subset
    uv run python scripts/fetch_all.py --leagues EPL LALIGA # subset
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

_FD_CODES: dict[str, str] = {
    "EPL": "PL",
    "LALIGA": "PD",
    "SERIEA": "SA",
    "BUNDESLIGA": "BL1",
    "LIGUE1": "FL1",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-fetch leagues from football-data.org")
    parser.add_argument(
        "--seasons", nargs="+", type=int, default=[2023, 2024],
        help="Season start years to fetch (free tier covers last 2 completed seasons)",
    )
    parser.add_argument(
        "--leagues", nargs="+", choices=list(_FD_CODES.keys()), default=list(_FD_CODES.keys()),
        help="League codes to fetch",
    )
    args = parser.parse_args()

    init_db()
    seed_leagues()

    # Load league rows once
    with get_session() as session:
        league_map: dict[str, League] = {
            row.code: row
            for row in session.execute(
                select(League).where(League.code.in_(args.leagues))
            ).scalars().all()
        }

    total = len(args.leagues) * len(args.seasons)
    done = 0
    errors: list[str] = []

    for league_code in args.leagues:
        league = league_map.get(league_code)
        if league is None:
            print(f"[SKIP] {league_code} not found in DB")
            continue

        fd_code = _FD_CODES[league_code]

        for season in args.seasons:
            done += 1
            print(f"\n[{done}/{total}] {league_code} {season} ...", flush=True)
            try:
                with get_session() as session:
                    # Re-attach to this session
                    lg = session.execute(
                        select(League).where(League.id == league.id)
                    ).scalar_one()
                    stats = asyncio.run(ingest_fd_season(session, lg, fd_code, season))
                print(f"       teams={stats['teams']}  matches={stats['matches']}  skipped={stats['skipped']}")
            except Exception as exc:
                msg = f"{league_code} {season}: {exc}"
                errors.append(msg)
                print(f"  [ERROR] {msg}")

    print(f"\nFinished {done} fetches.")
    if errors:
        print(f"{len(errors)} error(s):")
        for e in errors:
            print(f"  {e}")


if __name__ == "__main__":
    main()
