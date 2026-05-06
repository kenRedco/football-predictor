from datetime import datetime, timezone
from typing import Generator

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from src.data.storage.models import Base, League, Match, MatchStats, Odds, Team


@pytest.fixture
def db_session() -> Generator[Session, None, None]:
    engine = create_engine("sqlite:///:memory:", echo=False)
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session
    engine.dispose()


def _make_league(code: str = "EPL") -> League:
    return League(
        code=code,
        name="English Premier League",
        country="England",
        tier=1,
        source="football_data_api",
    )


def test_create_and_query_league(db_session: Session) -> None:
    db_session.add(_make_league())
    db_session.commit()

    result = db_session.execute(select(League).where(League.code == "EPL")).scalar_one()
    assert result.name == "English Premier League"
    assert result.id is not None


def test_create_team(db_session: Session) -> None:
    league = _make_league()
    db_session.add(league)
    db_session.flush()

    team = Team(league_id=league.id, name="Arsenal", normalized_name="arsenal")
    db_session.add(team)
    db_session.commit()

    result = db_session.execute(
        select(Team).where(Team.normalized_name == "arsenal")
    ).scalar_one()
    assert result.name == "Arsenal"
    assert result.league_id == league.id


def test_create_match_full_roundtrip(db_session: Session) -> None:
    league = _make_league()
    db_session.add(league)
    db_session.flush()

    home = Team(league_id=league.id, name="Arsenal", normalized_name="arsenal")
    away = Team(league_id=league.id, name="Chelsea", normalized_name="chelsea")
    db_session.add_all([home, away])
    db_session.flush()

    match = Match(
        league_id=league.id,
        season="2024-25",
        matchday=1,
        kickoff_utc=datetime(2024, 9, 1, 15, 0, tzinfo=timezone.utc),
        home_team_id=home.id,
        away_team_id=away.id,
        status="scheduled",
        source="football_data_api",
        external_id="fd-001",
    )
    db_session.add(match)
    db_session.commit()

    result = db_session.execute(
        select(Match).where(Match.external_id == "fd-001")
    ).scalar_one()
    assert result.season == "2024-25"
    assert result.home_team_id == home.id
    assert result.away_team_id == away.id
    assert result.league_id == league.id


def test_match_stats_relationship(db_session: Session) -> None:
    league = _make_league()
    db_session.add(league)
    db_session.flush()

    home = Team(league_id=league.id, name="Arsenal", normalized_name="arsenal")
    away = Team(league_id=league.id, name="Chelsea", normalized_name="chelsea")
    db_session.add_all([home, away])
    db_session.flush()

    match = Match(
        league_id=league.id,
        season="2024-25",
        kickoff_utc=datetime(2024, 9, 1, 15, 0, tzinfo=timezone.utc),
        home_team_id=home.id,
        away_team_id=away.id,
        status="finished",
        home_goals=2,
        away_goals=1,
        source="football_data_api",
    )
    db_session.add(match)
    db_session.flush()

    stats = MatchStats(
        match_id=match.id,
        home_shots=15,
        away_shots=8,
        home_shots_on_target=6,
        away_shots_on_target=3,
        home_possession=58.5,
        away_possession=41.5,
    )
    db_session.add(stats)
    db_session.commit()

    result = db_session.execute(select(Match).where(Match.id == match.id)).scalar_one()
    assert result.stats is not None
    assert result.stats.home_shots == 15
    assert result.stats.home_possession == 58.5
    assert result.home_goals == 2


def test_odds_attached_to_match(db_session: Session) -> None:
    league = _make_league()
    db_session.add(league)
    db_session.flush()

    home = Team(league_id=league.id, name="Arsenal", normalized_name="arsenal")
    away = Team(league_id=league.id, name="Chelsea", normalized_name="chelsea")
    db_session.add_all([home, away])
    db_session.flush()

    match = Match(
        league_id=league.id,
        season="2024-25",
        kickoff_utc=datetime(2024, 9, 1, 15, 0, tzinfo=timezone.utc),
        home_team_id=home.id,
        away_team_id=away.id,
        status="scheduled",
        source="football_data_api",
    )
    db_session.add(match)
    db_session.flush()

    odds = Odds(
        match_id=match.id,
        bookmaker="Betway",
        market="1X2",
        home_odds=2.1,
        draw_odds=3.4,
        away_odds=3.8,
        captured_at=datetime(2024, 9, 1, 14, 0, tzinfo=timezone.utc),
        is_closing_line=False,
    )
    db_session.add(odds)
    db_session.commit()

    result = db_session.execute(select(Match).where(Match.id == match.id)).scalar_one()
    assert len(result.odds) == 1
    assert result.odds[0].bookmaker == "Betway"
    assert result.odds[0].home_odds == 2.1


def test_unique_source_external_id(db_session: Session) -> None:
    league = _make_league()
    db_session.add(league)
    db_session.flush()

    home = Team(league_id=league.id, name="Arsenal", normalized_name="arsenal")
    away = Team(league_id=league.id, name="Chelsea", normalized_name="chelsea")
    db_session.add_all([home, away])
    db_session.flush()

    m1 = Match(
        league_id=league.id,
        season="2024-25",
        kickoff_utc=datetime(2024, 9, 1, 15, 0, tzinfo=timezone.utc),
        home_team_id=home.id,
        away_team_id=away.id,
        status="scheduled",
        source="football_data_api",
        external_id="dup-001",
    )
    db_session.add(m1)
    db_session.commit()

    m2 = Match(
        league_id=league.id,
        season="2024-25",
        kickoff_utc=datetime(2024, 9, 1, 15, 0, tzinfo=timezone.utc),
        home_team_id=home.id,
        away_team_id=away.id,
        status="scheduled",
        source="football_data_api",
        external_id="dup-001",
    )
    db_session.add(m2)
    with pytest.raises(Exception):
        db_session.commit()
