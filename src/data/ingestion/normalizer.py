"""Convert raw API / scraper payloads into validated Pydantic schemas."""
from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timezone
from typing import Any

from src.data.schemas import MatchSchema, MatchStatus, Source, TeamSchema


def normalize_team_name(name: str) -> str:
    """Return a lowercase, diacritic-free, slug-form name for cross-source fuzzy matching.

    Strips FC/CF/AFC suffixes that differ across data providers.
    Keeps meaningful words like 'United' / 'City' intact to avoid collisions.
    """
    nfkd = unicodedata.normalize("NFKD", name)
    ascii_name = "".join(c for c in nfkd if not unicodedata.combining(c))
    slug = ascii_name.lower()
    for suffix in (" fc", " f.c.", " football club", " cf", " afc"):
        if slug.endswith(suffix):
            slug = slug[: -len(suffix)]
            break
    slug = re.sub(r"[^\w\s-]", "", slug)
    slug = re.sub(r"[\s-]+", "_", slug.strip())
    return slug


def parse_utc(dt_str: str) -> datetime:
    """Parse ISO-8601 / Z-suffix string to an aware UTC datetime."""
    return datetime.fromisoformat(dt_str.replace("Z", "+00:00")).astimezone(timezone.utc)


def season_year_to_str(start_year: int) -> str:
    """2024 → '2024-25'."""
    return f"{start_year}-{str(start_year + 1)[-2:]}"


# ── football-data.org ────────────────────────────────────────────────────────

_FD_STATUS: dict[str, MatchStatus] = {
    "SCHEDULED": MatchStatus.SCHEDULED,
    "TIMED": MatchStatus.SCHEDULED,
    "IN_PLAY": MatchStatus.LIVE,
    "PAUSED": MatchStatus.LIVE,
    "FINISHED": MatchStatus.FINISHED,
    "POSTPONED": MatchStatus.POSTPONED,
    "SUSPENDED": MatchStatus.POSTPONED,
    "CANCELLED": MatchStatus.POSTPONED,
}


class FootballDataNormalizer:
    @staticmethod
    def team(raw: dict[str, Any], league_id: int) -> TeamSchema:
        name: str = raw["name"]
        return TeamSchema(
            league_id=league_id,
            name=name,
            normalized_name=normalize_team_name(name),
            founded_year=raw.get("founded"),
        )

    @staticmethod
    def match(
        raw: dict[str, Any],
        league_id: int,
        season_year: int,
        home_team_id: int,
        away_team_id: int,
    ) -> MatchSchema:
        full_time = raw.get("score", {}).get("fullTime", {})
        return MatchSchema(
            league_id=league_id,
            season=season_year_to_str(season_year),
            matchday=raw.get("matchday"),
            kickoff_utc=parse_utc(raw["utcDate"]),
            home_team_id=home_team_id,
            away_team_id=away_team_id,
            status=_FD_STATUS.get(raw.get("status", ""), MatchStatus.SCHEDULED),
            home_goals=full_time.get("home"),
            away_goals=full_time.get("away"),
            source=Source.FOOTBALL_DATA_API,
            external_id=str(raw["id"]),
        )


# ── SofaScore ────────────────────────────────────────────────────────────────

_SS_STATUS: dict[str, MatchStatus] = {
    "notstarted": MatchStatus.SCHEDULED,
    "inprogress": MatchStatus.LIVE,
    "finished": MatchStatus.FINISHED,
    "postponed": MatchStatus.POSTPONED,
    "canceled": MatchStatus.POSTPONED,
}


class SofaScoreNormalizer:
    @staticmethod
    def team(raw: dict[str, Any], league_id: int) -> TeamSchema:
        name: str = raw["name"]
        return TeamSchema(
            league_id=league_id,
            name=name,
            normalized_name=normalize_team_name(name),
        )

    @staticmethod
    def match(
        raw: dict[str, Any],
        league_id: int,
        season_label: str,
        home_team_id: int,
        away_team_id: int,
    ) -> MatchSchema:
        status_type: str = raw.get("status", {}).get("type", "notstarted")
        home_score = raw.get("homeScore", {})
        away_score = raw.get("awayScore", {})
        kickoff = datetime.fromtimestamp(raw["startTimestamp"], tz=timezone.utc)
        return MatchSchema(
            league_id=league_id,
            season=season_label,
            matchday=raw.get("roundInfo", {}).get("round"),
            kickoff_utc=kickoff,
            home_team_id=home_team_id,
            away_team_id=away_team_id,
            status=_SS_STATUS.get(status_type, MatchStatus.SCHEDULED),
            home_goals=home_score.get("current"),
            away_goals=away_score.get("current"),
            source=Source.SOFASCORE,
            external_id=str(raw["id"]),
        )
