"""Core data types shared across all feature providers."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime


@dataclass(frozen=True)
class MatchRow:
    """Immutable match record used by all feature providers.

    history lists passed to providers contain only matches whose kickoff_utc
    is strictly BEFORE this match's kickoff, guaranteeing no data leakage.
    """

    match_id: int
    kickoff_utc: datetime
    league_id: int
    season: str
    home_team_id: int
    away_team_id: int
    home_goals: int | None
    away_goals: int | None
    home_xg: float | None = field(default=None)
    away_xg: float | None = field(default=None)
    matchday: int | None = field(default=None)


class FeatureProvider(ABC):
    """Compute a flat dict of features for one match given prior history."""

    @abstractmethod
    def compute(self, match: MatchRow, history: list[MatchRow]) -> dict[str, float]:
        """Return feature dict using ONLY history (kickoff < match.kickoff_utc)."""
        ...

    def on_result(self, match: MatchRow) -> None:
        """Called after features are recorded so stateful providers can update.

        Only called when match has a known result (home_goals is not None).
        Override in stateful providers such as Elo.
        """
