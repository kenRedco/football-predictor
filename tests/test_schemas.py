from datetime import datetime, timezone

import pytest

from src.data.schemas import (
    LeagueSchema,
    Market,
    MatchSchema,
    MatchStatus,
    OddsSchema,
    Source,
    TeamSchema,
)


def test_league_valid() -> None:
    league = LeagueSchema(
        code="EPL",
        name="English Premier League",
        country="England",
        tier=1,
        source=Source.FOOTBALL_DATA_API,
    )
    assert league.code == "EPL"
    assert league.tier == 1


def test_league_tier_out_of_range() -> None:
    with pytest.raises(Exception):
        LeagueSchema(
            code="EPL",
            name="EPL",
            country="England",
            tier=10,
            source=Source.FOOTBALL_DATA_API,
        )


def test_league_code_too_short() -> None:
    with pytest.raises(Exception):
        LeagueSchema(
            code="E",
            name="EPL",
            country="England",
            tier=1,
            source=Source.FOOTBALL_DATA_API,
        )


def test_team_valid() -> None:
    team = TeamSchema(league_id=1, name="Arsenal", normalized_name="arsenal")
    assert team.normalized_name == "arsenal"


def test_team_invalid_league_id() -> None:
    with pytest.raises(Exception):
        TeamSchema(league_id=0, name="Arsenal", normalized_name="arsenal")


def test_match_valid() -> None:
    match = MatchSchema(
        league_id=1,
        season="2024-25",
        kickoff_utc=datetime(2024, 9, 1, 15, 0, tzinfo=timezone.utc),
        home_team_id=1,
        away_team_id=2,
        status=MatchStatus.SCHEDULED,
        source=Source.FOOTBALL_DATA_API,
    )
    assert match.home_team_id != match.away_team_id


def test_match_same_teams_rejected() -> None:
    with pytest.raises(Exception):
        MatchSchema(
            league_id=1,
            season="2024-25",
            kickoff_utc=datetime(2024, 9, 1, 15, 0, tzinfo=timezone.utc),
            home_team_id=1,
            away_team_id=1,
            source=Source.FOOTBALL_DATA_API,
        )


def test_match_negative_goals_rejected() -> None:
    with pytest.raises(Exception):
        MatchSchema(
            league_id=1,
            season="2024-25",
            kickoff_utc=datetime(2024, 9, 1, 15, 0, tzinfo=timezone.utc),
            home_team_id=1,
            away_team_id=2,
            home_goals=-1,
            source=Source.FOOTBALL_DATA_API,
        )


def test_match_invalid_season_format() -> None:
    with pytest.raises(Exception):
        MatchSchema(
            league_id=1,
            season="2024/25",
            kickoff_utc=datetime(2024, 9, 1, 15, 0, tzinfo=timezone.utc),
            home_team_id=1,
            away_team_id=2,
            source=Source.FOOTBALL_DATA_API,
        )


def test_match_with_result() -> None:
    match = MatchSchema(
        league_id=1,
        season="2024-25",
        kickoff_utc=datetime(2024, 9, 1, 15, 0, tzinfo=timezone.utc),
        home_team_id=1,
        away_team_id=2,
        status=MatchStatus.FINISHED,
        home_goals=2,
        away_goals=1,
        home_xg=1.8,
        away_xg=0.9,
        source=Source.FBREF,
    )
    assert match.home_goals == 2
    assert match.status == MatchStatus.FINISHED


def test_odds_valid() -> None:
    odds = OddsSchema(
        match_id=1,
        bookmaker="Betway",
        market=Market.ONE_X_TWO,
        home_odds=2.1,
        draw_odds=3.4,
        away_odds=3.8,
        captured_at=datetime(2024, 9, 1, 14, 0, tzinfo=timezone.utc),
    )
    assert odds.market == Market.ONE_X_TWO
    assert odds.is_closing_line is False


def test_odds_sub_one_rejected() -> None:
    with pytest.raises(Exception):
        OddsSchema(
            match_id=1,
            bookmaker="Betway",
            market=Market.ONE_X_TWO,
            home_odds=0.5,
            captured_at=datetime(2024, 9, 1, 14, 0, tzinfo=timezone.utc),
        )


def test_odds_btts_market() -> None:
    odds = OddsSchema(
        match_id=1,
        bookmaker="Bet365",
        market=Market.BTTS,
        btts_yes_odds=1.85,
        btts_no_odds=1.95,
        captured_at=datetime(2024, 9, 1, 14, 0, tzinfo=timezone.utc),
        is_closing_line=True,
    )
    assert odds.btts_yes_odds == 1.85
    assert odds.is_closing_line is True
