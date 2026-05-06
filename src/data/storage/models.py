from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class League(Base):
    __tablename__ = "leagues"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    code: Mapped[str] = mapped_column(String(20), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    country: Mapped[str] = mapped_column(String(100), nullable=False)
    tier: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    source: Mapped[str] = mapped_column(String(50), nullable=False)

    teams: Mapped[list[Team]] = relationship("Team", back_populates="league")
    matches: Mapped[list[Match]] = relationship("Match", back_populates="league")


class Team(Base):
    __tablename__ = "teams"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    league_id: Mapped[int] = mapped_column(ForeignKey("leagues.id"), nullable=False)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    # lowercase, no diacritics — for fuzzy matching across sources
    normalized_name: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    founded_year: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    league: Mapped[League] = relationship("League", back_populates="teams")
    home_matches: Mapped[list[Match]] = relationship(
        "Match", foreign_keys="Match.home_team_id", back_populates="home_team"
    )
    away_matches: Mapped[list[Match]] = relationship(
        "Match", foreign_keys="Match.away_team_id", back_populates="away_team"
    )

    __table_args__ = (
        Index("ix_teams_league_normalized", "league_id", "normalized_name"),
    )


class Match(Base):
    __tablename__ = "matches"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    league_id: Mapped[int] = mapped_column(ForeignKey("leagues.id"), nullable=False)
    season: Mapped[str] = mapped_column(String(9), nullable=False)  # e.g. "2024-25"
    matchday: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    kickoff_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    home_team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"), nullable=False)
    away_team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="scheduled")
    home_goals: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    away_goals: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    home_xg: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    away_xg: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(String(50), nullable=False)
    external_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)

    league: Mapped[League] = relationship("League", back_populates="matches")
    home_team: Mapped[Team] = relationship(
        "Team", foreign_keys=[home_team_id], back_populates="home_matches"
    )
    away_team: Mapped[Team] = relationship(
        "Team", foreign_keys=[away_team_id], back_populates="away_matches"
    )
    stats: Mapped[Optional[MatchStats]] = relationship(
        "MatchStats", back_populates="match", uselist=False
    )
    odds: Mapped[list[Odds]] = relationship("Odds", back_populates="match")
    predictions: Mapped[list[Prediction]] = relationship("Prediction", back_populates="match")

    __table_args__ = (
        Index("ix_matches_kickoff", "kickoff_utc"),
        Index("ix_matches_league_season", "league_id", "season"),
        UniqueConstraint("source", "external_id", name="uq_matches_source_external"),
    )


class MatchStats(Base):
    __tablename__ = "match_stats"

    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id"), primary_key=True)
    home_shots: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    away_shots: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    home_shots_on_target: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    away_shots_on_target: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    home_corners: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    away_corners: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    home_fouls: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    away_fouls: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    home_yellows: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    away_yellows: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    home_reds: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    away_reds: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    home_possession: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    away_possession: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    match: Mapped[Match] = relationship("Match", back_populates="stats")


class Odds(Base):
    __tablename__ = "odds"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id"), nullable=False)
    bookmaker: Mapped[str] = mapped_column(String(50), nullable=False)
    market: Mapped[str] = mapped_column(String(20), nullable=False)  # 1X2, OU25, BTTS
    home_odds: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    draw_odds: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    away_odds: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    over_odds: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    under_odds: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    btts_yes_odds: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    btts_no_odds: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    captured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    is_closing_line: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    match: Mapped[Match] = relationship("Match", back_populates="odds")

    __table_args__ = (
        Index("ix_odds_match_bookmaker_market", "match_id", "bookmaker", "market"),
    )


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id"), nullable=False)
    model_version: Mapped[str] = mapped_column(String(50), nullable=False)
    predicted_home_goals: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    predicted_away_goals: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    prob_home: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    prob_draw: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    prob_away: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    prob_over_25: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    prob_btts: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    match: Mapped[Match] = relationship("Match", back_populates="predictions")

    __table_args__ = (
        Index("ix_predictions_match_model", "match_id", "model_version"),
    )
