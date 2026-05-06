"""Rolling-form feature provider.

Computes per-team metrics over their last N matches before a given kickoff.
All features are prefixed `home_` or `away_` (perspective of each team in
the current fixture). NaN is emitted for xG fields when no xG data exists.
"""
from __future__ import annotations

from src.features.base import FeatureProvider, MatchRow

_NAN = float("nan")


def _team_prior(
    history: list[MatchRow],
    team_id: int,
    venue: str = "all",
) -> list[MatchRow]:
    """Return `history` matches involving `team_id`, filtered by venue."""
    out: list[MatchRow] = []
    for m in history:
        is_home = m.home_team_id == team_id
        is_away = m.away_team_id == team_id
        if venue == "home" and is_home:
            out.append(m)
        elif venue == "away" and is_away:
            out.append(m)
        elif venue == "all" and (is_home or is_away):
            out.append(m)
    return sorted(out, key=lambda m: m.kickoff_utc, reverse=True)


def _aggregate(matches: list[MatchRow], team_id: int) -> dict[str, float]:
    """Aggregate match statistics into per-game averages."""
    pts = gf = ga = cs = fts = n = 0
    xgf_vals: list[float] = []
    xga_vals: list[float] = []

    for m in matches:
        if m.home_goals is None or m.away_goals is None:
            continue
        is_home = m.home_team_id == team_id
        tg = m.home_goals if is_home else m.away_goals
        og = m.away_goals if is_home else m.home_goals
        gf += tg
        ga += og
        if tg > og:
            pts += 3
        elif tg == og:
            pts += 1
        if og == 0:
            cs += 1
        if tg == 0:
            fts += 1
        n += 1
        txg = m.home_xg if is_home else m.away_xg
        oxg = m.away_xg if is_home else m.home_xg
        if txg is not None:
            xgf_vals.append(txg)
        if oxg is not None:
            xga_vals.append(oxg)

    if n == 0:
        return {
            "ppg": 0.0, "gf": 0.0, "ga": 0.0, "gd": 0.0,
            "xgf": _NAN, "xga": _NAN, "cs_pct": 0.0, "fts_pct": 0.0,
        }

    return {
        "ppg": pts / n,
        "gf": gf / n,
        "ga": ga / n,
        "gd": (gf - ga) / n,
        "xgf": sum(xgf_vals) / len(xgf_vals) if xgf_vals else _NAN,
        "xga": sum(xga_vals) / len(xga_vals) if xga_vals else _NAN,
        "cs_pct": cs / n,
        "fts_pct": fts / n,
    }


class FormProvider(FeatureProvider):
    """Rolling form features for windows of 5 and 10 matches."""

    def __init__(self, windows: tuple[int, ...] = (5, 10)) -> None:
        self.windows = windows

    def compute(self, match: MatchRow, history: list[MatchRow]) -> dict[str, float]:
        features: dict[str, float] = {}

        for side, team_id in (("home", match.home_team_id), ("away", match.away_team_id)):
            venue = side  # home team's venue stat = home games; away team's = away games
            all_prior = _team_prior(history, team_id, "all")
            venue_prior = _team_prior(history, team_id, venue)

            for w in self.windows:
                stats = _aggregate(all_prior[:w], team_id)
                for key, val in stats.items():
                    features[f"{side}_{key}_{w}"] = val
                # Venue-specific ppg
                features[f"{side}_venue_ppg_{w}"] = _aggregate(venue_prior[:w], team_id)["ppg"]

            # Days rest since last match (default 7 if no history)
            features[f"{side}_days_rest"] = (
                float(
                    max(
                        0,
                        (
                            match.kickoff_utc.replace(tzinfo=None)
                            - all_prior[0].kickoff_utc.replace(tzinfo=None)
                        ).days,
                    )
                )
                if all_prior
                else 7.0
            )

        return features
