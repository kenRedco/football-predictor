"""DB query helpers used by the CLI display layer."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, aliased

from src.data.storage.models import League, Match, Prediction, Team


def upcoming_with_predictions(
    session: Session,
    league_code: str | None = None,
    days: int = 7,
    model_version: str | None = None,
) -> list[dict[str, Any]]:
    """Return upcoming matches joined with the latest prediction for each."""
    now = datetime.now(tz=timezone.utc)
    cutoff = now + timedelta(days=days)

    HomeTeam = aliased(Team)
    AwayTeam = aliased(Team)

    q = (
        select(Match, League, HomeTeam, AwayTeam)
        .join(League, League.id == Match.league_id)
        .join(HomeTeam, HomeTeam.id == Match.home_team_id)
        .join(AwayTeam, AwayTeam.id == Match.away_team_id)
        .where(
            Match.status == "scheduled",
            Match.kickoff_utc >= now,
            Match.kickoff_utc <= cutoff,
        )
        .order_by(Match.kickoff_utc)
    )
    if league_code:
        q = q.where(League.code == league_code)

    rows = []
    for match, league, home, away in session.execute(q).all():
        pred_q = select(Prediction).where(Prediction.match_id == match.id)
        if model_version:
            pred_q = pred_q.where(Prediction.model_version == model_version)
        pred_q = pred_q.order_by(Prediction.generated_at.desc()).limit(1)
        pred = session.execute(pred_q).scalar_one_or_none()

        rows.append(
            {
                "match_id": match.id,
                "league": league.code,
                "kickoff_utc": match.kickoff_utc,
                "home": home.name,
                "away": away.name,
                "prob_home": pred.prob_home if pred else None,
                "prob_draw": pred.prob_draw if pred else None,
                "prob_away": pred.prob_away if pred else None,
                "prob_over_25": pred.prob_over_25 if pred else None,
                "prob_btts": pred.prob_btts if pred else None,
                "model_version": pred.model_version if pred else None,
            }
        )
    return rows


def recent_results(
    session: Session,
    league_code: str | None = None,
    last: int = 20,
) -> list[dict[str, Any]]:
    """Return finished matches with the prediction made for each (if any)."""
    HomeTeam = aliased(Team)
    AwayTeam = aliased(Team)

    q = (
        select(Match, League, HomeTeam, AwayTeam)
        .join(League, League.id == Match.league_id)
        .join(HomeTeam, HomeTeam.id == Match.home_team_id)
        .join(AwayTeam, AwayTeam.id == Match.away_team_id)
        .where(Match.status == "finished", Match.home_goals.is_not(None))
        .order_by(Match.kickoff_utc.desc())
        .limit(last)
    )
    if league_code:
        q = q.where(League.code == league_code)

    rows = []
    for match, league, home, away in session.execute(q).all():
        pred = session.execute(
            select(Prediction)
            .where(Prediction.match_id == match.id)
            .order_by(Prediction.generated_at.desc())
            .limit(1)
        ).scalar_one_or_none()

        actual = (
            "H" if match.home_goals > match.away_goals  # type: ignore[operator]
            else "A" if match.home_goals < match.away_goals  # type: ignore[operator]
            else "D"
        )
        predicted = None
        if pred:
            probs = {"H": pred.prob_home, "D": pred.prob_draw, "A": pred.prob_away}
            predicted = max(probs, key=lambda k: probs[k])  # type: ignore[arg-type, return-value]

        rows.append(
            {
                "league": league.code,
                "kickoff_utc": match.kickoff_utc,
                "home": home.name,
                "away": away.name,
                "score": f"{match.home_goals}-{match.away_goals}",
                "actual": actual,
                "predicted": predicted,
                "correct": (predicted == actual) if predicted else None,
                "prob_home": pred.prob_home if pred else None,
                "prob_draw": pred.prob_draw if pred else None,
                "prob_away": pred.prob_away if pred else None,
            }
        )
    return rows


def seasons_with_upcoming(session: Session) -> list[tuple[str, str]]:
    """Return [(league_code, season)] pairs that still have scheduled matches."""
    rows = session.execute(
        select(League.code, Match.season)
        .join(Match, Match.league_id == League.id)
        .where(Match.status == "scheduled")
        .group_by(League.code, Match.season)
        .order_by(League.code, Match.season)
    ).all()
    return [(str(code), str(season)) for code, season in rows]


def db_status(session: Session) -> dict[str, Any]:
    """Return a high-level summary of what's in the database."""
    n_leagues = session.execute(select(func.count(League.id))).scalar_one()
    n_matches = session.execute(select(func.count(Match.id))).scalar_one()
    n_finished = session.execute(
        select(func.count(Match.id)).where(Match.status == "finished")
    ).scalar_one()
    n_upcoming = session.execute(
        select(func.count(Match.id)).where(Match.status == "scheduled")
    ).scalar_one()
    n_preds = session.execute(select(func.count(Prediction.id))).scalar_one()

    seasons = session.execute(
        select(League.code, Match.season, func.count(Match.id))
        .join(Match, Match.league_id == League.id)
        .group_by(League.code, Match.season)
        .order_by(League.code, Match.season)
    ).all()

    return {
        "n_leagues": n_leagues,
        "n_matches": n_matches,
        "n_finished": n_finished,
        "n_upcoming": n_upcoming,
        "n_predictions": n_preds,
        "seasons": [(code, season, n) for code, season, n in seasons],
    }
