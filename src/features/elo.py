"""Elo rating feature provider.

Implements a basic Elo system with home-advantage correction.
Ratings are updated sequentially via on_result(), so features always
reflect the state BEFORE the match — no leakage.
"""
from __future__ import annotations

from collections import defaultdict

from src.features.base import FeatureProvider, MatchRow

_INITIAL = 1500.0
_K = 20.0
_HOME_ADV = 100.0  # added to home team's effective rating when computing expected score


class EloSystem:
    """Mutable Elo rating store for a set of teams."""

    def __init__(
        self,
        initial: float = _INITIAL,
        k: float = _K,
        home_adv: float = _HOME_ADV,
    ) -> None:
        self._r: dict[int, float] = defaultdict(lambda: initial)
        self._initial = initial
        self.k = k
        self.home_adv = home_adv

    def get(self, team_id: int) -> float:
        return self._r[team_id]

    def win_prob(self, home_id: int, away_id: int) -> float:
        """P(home win) using logistic Elo formula with home advantage."""
        return self._expected(self._r[home_id] + self.home_adv, self._r[away_id])

    def update(self, home_id: int, away_id: int, home_goals: int, away_goals: int) -> None:
        ra = self._r[home_id] + self.home_adv
        rb = self._r[away_id]
        ea = self._expected(ra, rb)

        if home_goals > away_goals:
            sa, sb = 1.0, 0.0
        elif home_goals == away_goals:
            sa, sb = 0.5, 0.5
        else:
            sa, sb = 0.0, 1.0

        self._r[home_id] += self.k * (sa - ea)
        self._r[away_id] += self.k * (sb - (1.0 - ea))

    @staticmethod
    def _expected(ra: float, rb: float) -> float:
        return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))


class EloProvider(FeatureProvider):
    """Wraps EloSystem as a FeatureProvider; updates state after each result."""

    def __init__(
        self,
        initial: float = _INITIAL,
        k: float = _K,
        home_adv: float = _HOME_ADV,
    ) -> None:
        self._elo = EloSystem(initial=initial, k=k, home_adv=home_adv)

    def compute(self, match: MatchRow, history: list[MatchRow]) -> dict[str, float]:
        eh = self._elo.get(match.home_team_id)
        ea = self._elo.get(match.away_team_id)
        prob = self._elo.win_prob(match.home_team_id, match.away_team_id)
        return {
            "elo_home": eh,
            "elo_away": ea,
            "elo_diff": eh - ea,
            "elo_prob_home": prob,
        }

    def on_result(self, match: MatchRow) -> None:
        if match.home_goals is not None and match.away_goals is not None:
            self._elo.update(
                match.home_team_id,
                match.away_team_id,
                match.home_goals,
                match.away_goals,
            )
