"""Orchestrates a full football-data.org ingest for one competition season."""
from __future__ import annotations

from sqlalchemy.orm import Session

from src.data.ingestion.football_data import FootballDataClient
from src.data.ingestion.normalizer import FootballDataNormalizer
from src.data.storage.models import League
from src.data.storage.repository import MatchRepository, TeamRepository
from src.utils.logging import get_logger

logger = get_logger(__name__)


async def ingest_fd_season(
    session: Session,
    league: League,
    fd_competition_code: str,
    season_year: int,
) -> dict[str, int]:
    """Fetch teams + matches from football-data.org and persist (upsert) them.

    Returns a summary dict: {"teams": N, "matches": N, "skipped": N}.
    """
    norm = FootballDataNormalizer()
    team_repo = TeamRepository(session)
    match_repo = MatchRepository(session)
    stats = {"teams": 0, "matches": 0, "skipped": 0}

    async with FootballDataClient() as client:
        # 1. Sync teams first — build a mapping fd_team_id → our DB team_id
        raw_teams = await client.get_competition_teams(fd_competition_code, season_year)
        fd_to_db: dict[int, int] = {}
        for raw in raw_teams:
            team_schema = norm.team(raw, league.id)
            team = team_repo.upsert(team_schema)
            fd_to_db[int(raw["id"])] = team.id
            stats["teams"] += 1
        session.flush()

        # 2. Sync matches
        raw_matches = await client.get_competition_matches(fd_competition_code, season_year)
        for raw in raw_matches:
            home_id = fd_to_db.get(raw["homeTeam"]["id"])
            away_id = fd_to_db.get(raw["awayTeam"]["id"])
            if home_id is None or away_id is None:
                logger.warning(
                    "unknown_team_in_match",
                    fd_match_id=raw["id"],
                    home_fd=raw["homeTeam"]["id"],
                    away_fd=raw["awayTeam"]["id"],
                )
                stats["skipped"] += 1
                continue
            match_schema = norm.match(raw, league.id, season_year, home_id, away_id)
            match_repo.upsert(match_schema)
            stats["matches"] += 1

    session.commit()
    logger.info("ingest_complete", league=league.code, season=season_year, **stats)
    return stats
