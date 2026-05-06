"""Repository CRUD tests — in-memory SQLite, no network."""
from datetime import datetime, timezone
from typing import Generator

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from src.data.schemas import LeagueSchema, MatchSchema, MatchStatus, Source, TeamSchema
from src.data.storage.models import Base
from src.data.storage.repository import LeagueRepository, MatchRepository, TeamRepository


@pytest.fixture
def session() -> Generator[Session, None, None]:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        yield s
    engine.dispose()


# ── LeagueRepository ─────────────────────────────────────────────────────────


def _league_schema(code: str = "EPL") -> LeagueSchema:
    return LeagueSchema(
        code=code,
        name="English Premier League",
        country="England",
        tier=1,
        source=Source.FOOTBALL_DATA_API,
    )


def test_league_upsert_creates_new(session: Session) -> None:
    repo = LeagueRepository(session)
    league = repo.upsert(_league_schema())
    session.flush()
    assert league.id is not None
    assert league.code == "EPL"


def test_league_upsert_updates_existing(session: Session) -> None:
    repo = LeagueRepository(session)
    repo.upsert(_league_schema())
    session.flush()

    updated = repo.upsert(
        LeagueSchema(
            code="EPL",
            name="Premier League",  # changed
            country="England",
            tier=1,
            source=Source.FOOTBALL_DATA_API,
        )
    )
    session.flush()
    assert updated.name == "Premier League"
    assert session.query(type(updated)).filter_by(code="EPL").count() == 1  # still one row


def test_league_get_by_code_missing_returns_none(session: Session) -> None:
    repo = LeagueRepository(session)
    assert repo.get_by_code("NONEXISTENT") is None


# ── TeamRepository ────────────────────────────────────────────────────────────


def _make_league(session: Session, code: str = "EPL") -> int:
    repo = LeagueRepository(session)
    league = repo.upsert(_league_schema(code))
    session.flush()
    assert league.id is not None
    return int(league.id)


def test_team_upsert_creates_new(session: Session) -> None:
    league_id = _make_league(session)
    repo = TeamRepository(session)
    team = repo.upsert(
        TeamSchema(league_id=league_id, name="Arsenal FC", normalized_name="arsenal")
    )
    session.flush()
    assert team.id is not None
    assert team.name == "Arsenal FC"


def test_team_upsert_updates_existing(session: Session) -> None:
    league_id = _make_league(session)
    repo = TeamRepository(session)
    repo.upsert(TeamSchema(league_id=league_id, name="Arsenal", normalized_name="arsenal"))
    session.flush()

    updated = repo.upsert(
        TeamSchema(
            league_id=league_id,
            name="Arsenal FC",  # corrected name
            normalized_name="arsenal",
            founded_year=1886,
        )
    )
    session.flush()
    assert updated.name == "Arsenal FC"
    assert updated.founded_year == 1886
    assert session.query(type(updated)).filter_by(normalized_name="arsenal").count() == 1


def test_team_get_by_normalized_missing_returns_none(session: Session) -> None:
    league_id = _make_league(session)
    repo = TeamRepository(session)
    assert repo.get_by_normalized(league_id, "nonexistent") is None


# ── MatchRepository ───────────────────────────────────────────────────────────

_KICKOFF = datetime(2024, 9, 1, 15, 0, tzinfo=timezone.utc)


def _setup_match_fixtures(session: Session) -> tuple[int, int, int]:
    """Returns (league_id, home_team_id, away_team_id)."""
    league_id = _make_league(session)
    t_repo = TeamRepository(session)
    home = t_repo.upsert(TeamSchema(league_id=league_id, name="Arsenal", normalized_name="arsenal"))
    away = t_repo.upsert(TeamSchema(league_id=league_id, name="Chelsea", normalized_name="chelsea"))
    session.flush()
    assert home.id is not None and away.id is not None
    return league_id, int(home.id), int(away.id)


def _match_schema(league_id: int, home_id: int, away_id: int, ext_id: str = "fd-001") -> MatchSchema:
    return MatchSchema(
        league_id=league_id,
        season="2024-25",
        matchday=1,
        kickoff_utc=_KICKOFF,
        home_team_id=home_id,
        away_team_id=away_id,
        status=MatchStatus.SCHEDULED,
        source=Source.FOOTBALL_DATA_API,
        external_id=ext_id,
    )


def test_match_upsert_creates_new(session: Session) -> None:
    league_id, home_id, away_id = _setup_match_fixtures(session)
    repo = MatchRepository(session)
    match = repo.upsert(_match_schema(league_id, home_id, away_id))
    session.flush()
    assert match.id is not None
    assert match.status == "scheduled"


def test_match_upsert_updates_result(session: Session) -> None:
    league_id, home_id, away_id = _setup_match_fixtures(session)
    repo = MatchRepository(session)
    repo.upsert(_match_schema(league_id, home_id, away_id))
    session.flush()

    finished = MatchSchema(
        league_id=league_id,
        season="2024-25",
        matchday=1,
        kickoff_utc=_KICKOFF,
        home_team_id=home_id,
        away_team_id=away_id,
        status=MatchStatus.FINISHED,
        home_goals=2,
        away_goals=1,
        source=Source.FOOTBALL_DATA_API,
        external_id="fd-001",
    )
    updated = repo.upsert(finished)
    session.flush()
    assert updated.status == "finished"
    assert updated.home_goals == 2
    assert updated.away_goals == 1
    assert session.query(type(updated)).filter_by(external_id="fd-001").count() == 1


def test_match_upsert_no_external_id_always_inserts(session: Session) -> None:
    """Matches without an external_id (e.g. from scraping) are always inserted."""
    league_id, home_id, away_id = _setup_match_fixtures(session)
    repo = MatchRepository(session)
    schema = MatchSchema(
        league_id=league_id,
        season="2024-25",
        kickoff_utc=_KICKOFF,
        home_team_id=home_id,
        away_team_id=away_id,
        source=Source.FBREF,
    )
    m1 = repo.upsert(schema)
    m2 = repo.upsert(schema)
    session.flush()
    assert m1.id != m2.id


def test_match_get_by_external_missing_returns_none(session: Session) -> None:
    league_id, home_id, away_id = _setup_match_fixtures(session)
    repo = MatchRepository(session)
    assert repo.get_by_external("football_data_api", "does-not-exist") is None
