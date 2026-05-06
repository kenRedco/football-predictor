"""Head-to-head feature provider.

Looks back at the last `window` meetings between the two teams (regardless
of which was home/away) and reports win/draw/loss ratios and goal averages
from the perspective of the current home team.
"""
from __future__ import annotations

from src.features.base import FeatureProvider, MatchRow

_NAN = float("nan")


class H2HProvider(FeatureProvider):
    def __init__(self, window: int = 10) -> None:
        self.window = window

    def compute(self, match: MatchRow, history: list[MatchRow]) -> dict[str, float]:
        pair = {match.home_team_id, match.away_team_id}
        meetings = [
            m
            for m in history
            if {m.home_team_id, m.away_team_id} == pair
            and m.home_goals is not None
            and m.away_goals is not None
        ]
        meetings = sorted(meetings, key=lambda m: m.kickoff_utc, reverse=True)[: self.window]

        if not meetings:
            return {
                "h2h_count": 0.0,
                "h2h_home_win_ratio": _NAN,
                "h2h_draw_ratio": _NAN,
                "h2h_away_win_ratio": _NAN,
                "h2h_avg_goals": _NAN,
                "h2h_avg_home_goals": _NAN,
                "h2h_avg_away_goals": _NAN,
            }

        home_wins = draws = away_wins = 0
        total_goals = home_goals = away_goals_total = 0

        for m in meetings:
            # Normalise perspective: current home team is always "home" side
            if m.home_team_id == match.home_team_id:
                hg = m.home_goals
                ag = m.away_goals
            else:
                hg = m.away_goals
                ag = m.home_goals
            assert hg is not None and ag is not None
            total_goals += hg + ag
            home_goals += hg
            away_goals_total += ag
            if hg > ag:
                home_wins += 1
            elif hg == ag:
                draws += 1
            else:
                away_wins += 1

        n = len(meetings)
        return {
            "h2h_count": float(n),
            "h2h_home_win_ratio": home_wins / n,
            "h2h_draw_ratio": draws / n,
            "h2h_away_win_ratio": away_wins / n,
            "h2h_avg_goals": total_goals / n,
            "h2h_avg_home_goals": home_goals / n,
            "h2h_avg_away_goals": away_goals_total / n,
        }
