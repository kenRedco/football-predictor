from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, model_validator


class MatchStatus(str, Enum):
    SCHEDULED = "scheduled"
    LIVE = "live"
    FINISHED = "finished"
    POSTPONED = "postponed"


class Market(str, Enum):
    ONE_X_TWO = "1X2"
    OU25 = "OU25"
    BTTS = "BTTS"


class Source(str, Enum):
    FOOTBALL_DATA_API = "football_data_api"
    FBREF = "fbref"
    UNDERSTAT = "understat"
    SOFASCORE = "sofascore"


class LeagueSchema(BaseModel):
    code: str = Field(..., min_length=2, max_length=20)
    name: str = Field(..., min_length=1, max_length=100)
    country: str = Field(..., min_length=1, max_length=100)
    tier: int = Field(default=1, ge=1, le=5)
    source: Source


class TeamSchema(BaseModel):
    league_id: int = Field(..., gt=0)
    name: str = Field(..., min_length=1, max_length=100)
    normalized_name: str = Field(..., min_length=1, max_length=100)
    founded_year: Optional[int] = Field(default=None, ge=1800, le=2100)


class MatchSchema(BaseModel):
    league_id: int = Field(..., gt=0)
    season: str = Field(..., pattern=r"^\d{4}-\d{2}$")
    matchday: Optional[int] = Field(default=None, ge=1, le=50)
    kickoff_utc: datetime
    home_team_id: int = Field(..., gt=0)
    away_team_id: int = Field(..., gt=0)
    status: MatchStatus = MatchStatus.SCHEDULED
    home_goals: Optional[int] = Field(default=None, ge=0)
    away_goals: Optional[int] = Field(default=None, ge=0)
    home_xg: Optional[float] = Field(default=None, ge=0.0)
    away_xg: Optional[float] = Field(default=None, ge=0.0)
    source: Source
    external_id: Optional[str] = None

    @model_validator(mode="after")
    def home_away_differ(self) -> "MatchSchema":
        if self.home_team_id == self.away_team_id:
            raise ValueError("home_team_id and away_team_id must be different")
        return self


class MatchStatsSchema(BaseModel):
    match_id: int = Field(..., gt=0)
    home_shots: Optional[int] = Field(default=None, ge=0)
    away_shots: Optional[int] = Field(default=None, ge=0)
    home_shots_on_target: Optional[int] = Field(default=None, ge=0)
    away_shots_on_target: Optional[int] = Field(default=None, ge=0)
    home_corners: Optional[int] = Field(default=None, ge=0)
    away_corners: Optional[int] = Field(default=None, ge=0)
    home_fouls: Optional[int] = Field(default=None, ge=0)
    away_fouls: Optional[int] = Field(default=None, ge=0)
    home_yellows: Optional[int] = Field(default=None, ge=0)
    away_yellows: Optional[int] = Field(default=None, ge=0)
    home_reds: Optional[int] = Field(default=None, ge=0)
    away_reds: Optional[int] = Field(default=None, ge=0)
    home_possession: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    away_possession: Optional[float] = Field(default=None, ge=0.0, le=100.0)


class OddsSchema(BaseModel):
    match_id: int = Field(..., gt=0)
    bookmaker: str = Field(..., min_length=1, max_length=50)
    market: Market
    home_odds: Optional[float] = Field(default=None, gt=1.0)
    draw_odds: Optional[float] = Field(default=None, gt=1.0)
    away_odds: Optional[float] = Field(default=None, gt=1.0)
    over_odds: Optional[float] = Field(default=None, gt=1.0)
    under_odds: Optional[float] = Field(default=None, gt=1.0)
    btts_yes_odds: Optional[float] = Field(default=None, gt=1.0)
    btts_no_odds: Optional[float] = Field(default=None, gt=1.0)
    captured_at: datetime
    is_closing_line: bool = False


class PredictionSchema(BaseModel):
    match_id: int = Field(..., gt=0)
    model_version: str = Field(..., min_length=1, max_length=50)
    predicted_home_goals: Optional[float] = Field(default=None, ge=0.0)
    predicted_away_goals: Optional[float] = Field(default=None, ge=0.0)
    prob_home: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    prob_draw: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    prob_away: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    prob_over_25: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    prob_btts: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    generated_at: datetime
