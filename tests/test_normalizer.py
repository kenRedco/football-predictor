"""Unit tests for the normalizer — no HTTP, pure data transformation."""
from datetime import datetime, timezone

import pytest

from src.data.ingestion.normalizer import (
    FootballDataNormalizer,
    SofaScoreNormalizer,
    _FD_STATUS,
    normalize_team_name,
    parse_utc,
    season_year_to_str,
)
from src.data.schemas import MatchStatus, Source


# ── normalize_team_name ───────────────────────────────────────────────────────


def test_strips_fc_suffix() -> None:
    assert normalize_team_name("Arsenal FC") == "arsenal"


def test_strips_football_club() -> None:
    assert normalize_team_name("Liverpool Football Club") == "liverpool"


def test_strips_afc() -> None:
    assert normalize_team_name("Bournemouth AFC") == "bournemouth"


def test_preserves_meaningful_words() -> None:
    assert normalize_team_name("Manchester United") == "manchester_united"
    assert normalize_team_name("Manchester City") == "manchester_city"


def test_removes_diacritics() -> None:
    assert normalize_team_name("Atlético de Madrid") == "atletico_de_madrid"
    assert normalize_team_name("Borussia Mönchengladbach") == "borussia_monchengladbach"


def test_hyphen_becomes_underscore() -> None:
    assert normalize_team_name("Paris Saint-Germain FC") == "paris_saint_germain"


def test_ampersand_removed() -> None:
    # & is stripped as punctuation; multiple spaces collapse to single _
    result = normalize_team_name("Brighton & Hove Albion FC")
    assert result == "brighton_hove_albion"


def test_lowercase() -> None:
    assert normalize_team_name("ARSENAL FC") == "arsenal"


# ── parse_utc ─────────────────────────────────────────────────────────────────


def test_parse_utc_z_suffix() -> None:
    dt = parse_utc("2024-08-16T19:00:00Z")
    assert dt.tzinfo is not None
    assert dt.year == 2024 and dt.month == 8 and dt.day == 16


def test_parse_utc_offset() -> None:
    dt = parse_utc("2024-08-16T20:00:00+01:00")
    assert dt.tzinfo is not None
    assert dt.hour == 19  # converted to UTC


# ── season_year_to_str ────────────────────────────────────────────────────────


def test_season_2024() -> None:
    assert season_year_to_str(2024) == "2024-25"


def test_season_1999() -> None:
    assert season_year_to_str(1999) == "1999-00"


# ── FD status mapping ─────────────────────────────────────────────────────────


def test_fd_all_statuses_mapped() -> None:
    for key in ("SCHEDULED", "TIMED", "IN_PLAY", "PAUSED", "FINISHED", "POSTPONED"):
        assert key in _FD_STATUS


def test_fd_finished_maps_correctly() -> None:
    assert _FD_STATUS["FINISHED"] == MatchStatus.FINISHED


def test_fd_unknown_status_falls_back() -> None:
    from src.data.ingestion.normalizer import _FD_STATUS
    assert _FD_STATUS.get("NONSENSE", MatchStatus.SCHEDULED) == MatchStatus.SCHEDULED


# ── FootballDataNormalizer ────────────────────────────────────────────────────

_SAMPLE_TEAM = {
    "id": 57,
    "name": "Arsenal FC",
    "shortName": "Arsenal",
    "founded": 1886,
}

_SAMPLE_MATCH = {
    "id": 123456,
    "utcDate": "2024-08-16T19:00:00Z",
    "status": "FINISHED",
    "matchday": 1,
    "homeTeam": {"id": 57, "name": "Arsenal FC"},
    "awayTeam": {"id": 61, "name": "Wolverhampton Wanderers FC"},
    "score": {
        "fullTime": {"home": 2, "away": 0},
        "halfTime": {"home": 1, "away": 0},
    },
}


def test_fd_normalizer_team() -> None:
    schema = FootballDataNormalizer.team(_SAMPLE_TEAM, league_id=1)
    assert schema.name == "Arsenal FC"
    assert schema.normalized_name == "arsenal"
    assert schema.founded_year == 1886
    assert schema.league_id == 1


def test_fd_normalizer_match_goals() -> None:
    schema = FootballDataNormalizer.match(_SAMPLE_MATCH, 1, 2024, 10, 20)
    assert schema.home_goals == 2
    assert schema.away_goals == 0
    assert schema.status == MatchStatus.FINISHED
    assert schema.source == Source.FOOTBALL_DATA_API
    assert schema.external_id == "123456"


def test_fd_normalizer_match_kickoff_utc() -> None:
    schema = FootballDataNormalizer.match(_SAMPLE_MATCH, 1, 2024, 10, 20)
    assert schema.kickoff_utc == datetime(2024, 8, 16, 19, 0, tzinfo=timezone.utc)


def test_fd_normalizer_match_season() -> None:
    schema = FootballDataNormalizer.match(_SAMPLE_MATCH, 1, 2024, 10, 20)
    assert schema.season == "2024-25"


def test_fd_normalizer_match_null_score() -> None:
    raw = {**_SAMPLE_MATCH, "status": "SCHEDULED", "score": {"fullTime": {"home": None, "away": None}}}
    schema = FootballDataNormalizer.match(raw, 1, 2024, 10, 20)
    assert schema.home_goals is None
    assert schema.status == MatchStatus.SCHEDULED


# ── SofaScoreNormalizer ───────────────────────────────────────────────────────

_SAMPLE_SS_MATCH = {
    "id": 9876543,
    "startTimestamp": 1694941200,  # 2023-09-17 11:00 UTC
    "status": {"type": "finished", "code": 100},
    "roundInfo": {"round": 5},
    "homeTeam": {"id": 100, "name": "Gor Mahia"},
    "awayTeam": {"id": 101, "name": "AFC Leopards"},
    "homeScore": {"current": 2, "display": 2},
    "awayScore": {"current": 0, "display": 0},
}


def test_ss_normalizer_team() -> None:
    raw = {"id": 100, "name": "Gor Mahia"}
    schema = SofaScoreNormalizer.team(raw, league_id=6)
    assert schema.normalized_name == "gor_mahia"


def test_ss_normalizer_match_goals() -> None:
    schema = SofaScoreNormalizer.match(_SAMPLE_SS_MATCH, 6, "2023-24", 100, 101)
    assert schema.home_goals == 2
    assert schema.away_goals == 0
    assert schema.status == MatchStatus.FINISHED
    assert schema.source == Source.SOFASCORE
    assert schema.external_id == "9876543"


def test_ss_normalizer_match_round() -> None:
    schema = SofaScoreNormalizer.match(_SAMPLE_SS_MATCH, 6, "2023-24", 100, 101)
    assert schema.matchday == 5
