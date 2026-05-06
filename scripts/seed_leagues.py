"""Populate the leagues table from config/leagues.yaml. Idempotent."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from scripts.init_db import init_db
from src.data.schemas import LeagueSchema, Source
from src.data.storage.database import get_session
from src.data.storage.repository import LeagueRepository

_SOURCE_PRIORITY = ["football_data_api", "fbref", "understat", "sofascore"]


def _primary_source(sources: list[str]) -> Source:
    for s in _SOURCE_PRIORITY:
        if s in sources:
            return Source(s)
    return Source.SOFASCORE


def main() -> None:
    init_db()

    config_path = Path(__file__).resolve().parent.parent / "config" / "leagues.yaml"
    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)

    with get_session() as session:
        repo = LeagueRepository(session)
        for item in cfg["leagues"]:
            schema = LeagueSchema(
                code=item["code"],
                name=item["name"],
                country=item["country"],
                tier=item.get("tier", 1),
                source=_primary_source(item["sources"]),
            )
            league = repo.upsert(schema)
            print(f"  {league.code:<12} {league.name}")

    print("Leagues seeded.")


if __name__ == "__main__":
    main()
