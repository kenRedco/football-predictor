"""Assemble all feature providers into a single DataFrame.

Key invariant: for every match, features are computed from history
(kickoff_utc strictly less than the current match), then on_result() is
called to update stateful providers — guaranteeing zero look-ahead bias.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from src.features.base import FeatureProvider, MatchRow
from src.features.elo import EloProvider
from src.features.form import FormProvider
from src.features.h2h import H2HProvider
from src.features.strength import StrengthProvider


def _default_providers() -> list[FeatureProvider]:
    return [FormProvider(), EloProvider(), H2HProvider(), StrengthProvider()]


class FeatureBuilder:
    """Build a feature DataFrame from a list of MatchRow objects."""

    def __init__(self, providers: list[FeatureProvider] | None = None) -> None:
        self._providers: list[FeatureProvider] = (
            providers if providers is not None else _default_providers()
        )

    def build(self, matches: list[MatchRow]) -> pd.DataFrame:
        """Process matches chronologically and return one feature row per match.

        Unplayed matches (home_goals is None) receive NaN target columns but
        still get feature columns — useful for generating live predictions.
        """
        by_kickoff = sorted(matches, key=lambda m: m.kickoff_utc)
        records: list[dict[str, Any]] = []

        for i, match in enumerate(by_kickoff):
            # Strict less-than ensures simultaneous kick-offs don't see each other
            history = [m for m in by_kickoff[:i] if m.kickoff_utc < match.kickoff_utc]

            row: dict[str, Any] = {
                "match_id": match.match_id,
                "kickoff_utc": match.kickoff_utc,
                "league_id": match.league_id,
                "season": match.season,
                "matchday": match.matchday,
                "home_team_id": match.home_team_id,
                "away_team_id": match.away_team_id,
                "home_goals": match.home_goals,
                "away_goals": match.away_goals,
                "home_xg": match.home_xg,
                "away_xg": match.away_xg,
            }

            for provider in self._providers:
                row.update(provider.compute(match, history))

            # Target columns — only populated for completed matches
            if match.home_goals is not None and match.away_goals is not None:
                total = match.home_goals + match.away_goals
                row["result"] = (
                    "H"
                    if match.home_goals > match.away_goals
                    else "A"
                    if match.home_goals < match.away_goals
                    else "D"
                )
                row["over_25"] = int(total > 2)
                row["btts"] = int(match.home_goals > 0 and match.away_goals > 0)
                row["total_goals"] = total

                for provider in self._providers:
                    provider.on_result(match)

            records.append(row)

        return pd.DataFrame(records)
