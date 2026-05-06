"""Load matches from the database into MatchRow objects for feature building."""
from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.data.storage.models import Match
from src.features.base import MatchRow


def load_league_matches(
    session: Session,
    league_id: int,
    season: str,
) -> list[MatchRow]:
    """Return all matches for a league season, ordered by kickoff_utc."""
    rows = session.execute(
        select(Match)
        .where(Match.league_id == league_id, Match.season == season)
        .order_by(Match.kickoff_utc)
    ).scalars().all()

    return [
        MatchRow(
            match_id=int(m.id),  # type: ignore[arg-type]
            kickoff_utc=m.kickoff_utc,
            league_id=int(m.league_id),
            season=str(m.season),
            home_team_id=int(m.home_team_id),
            away_team_id=int(m.away_team_id),
            home_goals=m.home_goals,
            away_goals=m.away_goals,
            home_xg=m.home_xg,
            away_xg=m.away_xg,
            matchday=m.matchday,
        )
        for m in rows
    ]
