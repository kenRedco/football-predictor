"""CRUD repositories wrapping raw SQLAlchemy models."""
from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.data.schemas import LeagueSchema, MatchSchema, OddsSchema, TeamSchema
from src.data.storage.models import League, Match, Odds, Team


class LeagueRepository:
    def __init__(self, session: Session) -> None:
        self._s = session

    def get_by_code(self, code: str) -> League | None:
        return self._s.execute(
            select(League).where(League.code == code)
        ).scalar_one_or_none()

    def upsert(self, schema: LeagueSchema) -> League:
        existing = self.get_by_code(schema.code)
        if existing:
            existing.name = schema.name
            existing.country = schema.country
            existing.tier = schema.tier
            existing.source = schema.source.value
            return existing
        league = League(
            code=schema.code,
            name=schema.name,
            country=schema.country,
            tier=schema.tier,
            source=schema.source.value,
        )
        self._s.add(league)
        self._s.flush()
        return league


class TeamRepository:
    def __init__(self, session: Session) -> None:
        self._s = session

    def get_by_normalized(self, league_id: int, normalized_name: str) -> Team | None:
        return self._s.execute(
            select(Team).where(
                Team.league_id == league_id,
                Team.normalized_name == normalized_name,
            )
        ).scalar_one_or_none()

    def upsert(self, schema: TeamSchema) -> Team:
        existing = self.get_by_normalized(schema.league_id, schema.normalized_name)
        if existing:
            existing.name = schema.name
            if schema.founded_year is not None:
                existing.founded_year = schema.founded_year
            return existing
        team = Team(
            league_id=schema.league_id,
            name=schema.name,
            normalized_name=schema.normalized_name,
            founded_year=schema.founded_year,
        )
        self._s.add(team)
        self._s.flush()
        return team


class MatchRepository:
    def __init__(self, session: Session) -> None:
        self._s = session

    def get_by_external(self, source: str, external_id: str) -> Match | None:
        return self._s.execute(
            select(Match).where(
                Match.source == source,
                Match.external_id == external_id,
            )
        ).scalar_one_or_none()

    def upsert(self, schema: MatchSchema) -> Match:
        source_val = schema.source.value
        existing = (
            self.get_by_external(source_val, schema.external_id)
            if schema.external_id
            else None
        )
        if existing:
            existing.status = schema.status.value
            existing.home_goals = schema.home_goals
            existing.away_goals = schema.away_goals
            existing.home_xg = schema.home_xg
            existing.away_xg = schema.away_xg
            existing.matchday = schema.matchday
            return existing
        match = Match(
            league_id=schema.league_id,
            season=schema.season,
            matchday=schema.matchday,
            kickoff_utc=schema.kickoff_utc,
            home_team_id=schema.home_team_id,
            away_team_id=schema.away_team_id,
            status=schema.status.value,
            home_goals=schema.home_goals,
            away_goals=schema.away_goals,
            home_xg=schema.home_xg,
            away_xg=schema.away_xg,
            source=source_val,
            external_id=schema.external_id,
        )
        self._s.add(match)
        self._s.flush()
        return match


class OddsRepository:
    def __init__(self, session: Session) -> None:
        self._s = session

    def insert(self, schema: OddsSchema) -> Odds:
        """Odds are immutable snapshots — always insert, never update."""
        odds = Odds(
            match_id=schema.match_id,
            bookmaker=schema.bookmaker,
            market=schema.market.value,
            home_odds=schema.home_odds,
            draw_odds=schema.draw_odds,
            away_odds=schema.away_odds,
            over_odds=schema.over_odds,
            under_odds=schema.under_odds,
            btts_yes_odds=schema.btts_yes_odds,
            btts_no_odds=schema.btts_no_odds,
            captured_at=schema.captured_at,
            is_closing_line=schema.is_closing_line,
        )
        self._s.add(odds)
        self._s.flush()
        return odds
