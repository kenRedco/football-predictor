"""Attack and defence strength feature provider.

Attack strength  = team's goals-per-game / league-average goals-per-game
Defence strength = team's goals-conceded-per-game / league-average goals-per-game

Values > 1 are above-league-average (good attack, bad defence).
Requires at least `min_league_matches` completed fixtures to produce
meaningful estimates; falls back to 1.0 until then.
"""
from __future__ import annotations

from src.features.base import FeatureProvider, MatchRow

_MIN_LEAGUE = 5


class StrengthProvider(FeatureProvider):
    def __init__(self, window: int = 10, min_league_matches: int = _MIN_LEAGUE) -> None:
        self.window = window
        self.min_league_matches = min_league_matches

    def compute(self, match: MatchRow, history: list[MatchRow]) -> dict[str, float]:
        completed = [
            m for m in history if m.home_goals is not None and m.away_goals is not None
        ]

        if len(completed) < self.min_league_matches:
            return {
                "home_attack": 1.0,
                "home_defense": 1.0,
                "away_attack": 1.0,
                "away_defense": 1.0,
            }

        total = sum(m.home_goals + m.away_goals for m in completed)  # type: ignore[operator]
        # Divide by 2× matches so league_avg is goals *per team* per match (≈1.3 in EPL),
        # making attack/defence strengths ≈1.0 for an average team.
        league_avg = total / (2 * len(completed))

        def _strengths(team_id: int) -> tuple[float, float]:
            prior = [
                m
                for m in completed
                if m.home_team_id == team_id or m.away_team_id == team_id
            ]
            prior = sorted(prior, key=lambda m: m.kickoff_utc, reverse=True)[: self.window]
            if not prior or league_avg == 0.0:
                return 1.0, 1.0
            gf = sum(
                (m.home_goals if m.home_team_id == team_id else m.away_goals)
                for m in prior
            ) / len(prior)
            ga = sum(
                (m.away_goals if m.home_team_id == team_id else m.home_goals)
                for m in prior
            ) / len(prior)
            return gf / league_avg, ga / league_avg  # type: ignore[operator]

        h_att, h_def = _strengths(match.home_team_id)
        a_att, a_def = _strengths(match.away_team_id)

        return {
            "home_attack": h_att,
            "home_defense": h_def,
            "away_attack": a_att,
            "away_defense": a_def,
        }
