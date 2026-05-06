"""Feature-engineering tests — no DB, no network, pure computation."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from src.features.base import MatchRow
from src.features.builder import FeatureBuilder
from src.features.elo import EloSystem, EloProvider
from src.features.form import FormProvider, _aggregate, _team_prior
from src.features.h2h import H2HProvider
from src.features.strength import StrengthProvider

# ── Helpers ───────────────────────────────────────────────────────────────────

_T0 = datetime(2024, 8, 1, 15, 0, tzinfo=timezone.utc)


def _dt(offset_days: int) -> datetime:
    return _T0 + timedelta(days=offset_days)


def _match(
    match_id: int,
    home_id: int,
    away_id: int,
    home_goals: int | None,
    away_goals: int | None,
    offset_days: int = 0,
    xg: tuple[float, float] | None = None,
) -> MatchRow:
    return MatchRow(
        match_id=match_id,
        kickoff_utc=_dt(offset_days),
        league_id=1,
        season="2024-25",
        home_team_id=home_id,
        away_team_id=away_id,
        home_goals=home_goals,
        away_goals=away_goals,
        home_xg=xg[0] if xg else None,
        away_xg=xg[1] if xg else None,
    )


# ── EloSystem ─────────────────────────────────────────────────────────────────


def test_elo_initial_rating() -> None:
    elo = EloSystem(initial=1500.0)
    assert elo.get(99) == 1500.0


def test_elo_home_win_increases_home_rating() -> None:
    elo = EloSystem(initial=1500.0, k=20.0, home_adv=100.0)
    elo.update(1, 2, home_goals=2, away_goals=0)
    assert elo.get(1) > 1500.0
    assert elo.get(2) < 1500.0


def test_elo_away_win_increases_away_rating() -> None:
    elo = EloSystem(initial=1500.0, k=20.0, home_adv=100.0)
    elo.update(1, 2, home_goals=0, away_goals=1)
    # home advantage means away win is a bigger upset → larger swing
    assert elo.get(2) > elo.get(1)


def test_elo_draw_shifts_ratings_toward_expected() -> None:
    elo = EloSystem(initial=1500.0, k=20.0, home_adv=100.0)
    # With home advantage, home expected > 0.5, so draw slightly penalises home
    elo.update(1, 2, home_goals=1, away_goals=1)
    assert elo.get(1) < 1500.0
    assert elo.get(2) > 1500.0


def test_elo_ratings_sum_conserved() -> None:
    """Zero-sum: total Elo across two teams stays the same after each update."""
    elo = EloSystem()
    before = elo.get(1) + elo.get(2)
    elo.update(1, 2, 3, 1)
    after = elo.get(1) + elo.get(2)
    assert abs(before - after) < 1e-9


def test_elo_win_prob_is_symmetric_adjusted_for_home_adv() -> None:
    elo = EloSystem(home_adv=0.0)  # no home advantage → symmetric
    p = elo.win_prob(1, 2)
    assert abs(p - 0.5) < 1e-9


def test_elo_provider_no_leakage() -> None:
    """EloProvider features must reflect rating BEFORE the match."""
    provider = EloProvider(initial=1500.0, k=20.0)
    m1 = _match(1, home_id=1, away_id=2, home_goals=3, away_goals=0, offset_days=0)
    m2 = _match(2, home_id=1, away_id=2, home_goals=1, away_goals=0, offset_days=7)

    # Before any update, both at 1500
    f1 = provider.compute(m1, [])
    assert f1["elo_home"] == 1500.0

    provider.on_result(m1)  # update after m1

    f2 = provider.compute(m2, [m1])
    # After m1 (home win), home team's Elo should have risen
    assert f2["elo_home"] > 1500.0
    assert f2["elo_away"] < 1500.0


# ── _aggregate (form internals) ───────────────────────────────────────────────


def test_aggregate_empty_returns_zeros() -> None:
    stats = _aggregate([], team_id=1)
    assert stats["ppg"] == 0.0
    assert stats["gf"] == 0.0
    assert math.isnan(stats["xgf"])


def test_aggregate_three_wins() -> None:
    matches = [
        _match(i, home_id=1, away_id=2, home_goals=2, away_goals=0, offset_days=i)
        for i in range(3)
    ]
    stats = _aggregate(matches, team_id=1)
    assert stats["ppg"] == pytest.approx(3.0)
    assert stats["gf"] == pytest.approx(2.0)
    assert stats["ga"] == pytest.approx(0.0)
    assert stats["cs_pct"] == pytest.approx(1.0)
    assert stats["fts_pct"] == pytest.approx(0.0)


def test_aggregate_mixed_results() -> None:
    # W D L → 3+1+0=4 pts / 3 = 1.333 ppg
    matches = [
        _match(1, 1, 2, home_goals=2, away_goals=0, offset_days=0),  # win as home
        _match(2, 2, 1, home_goals=1, away_goals=1, offset_days=7),  # draw as away
        _match(3, 1, 2, home_goals=0, away_goals=2, offset_days=14),  # loss as home
    ]
    stats = _aggregate(matches, team_id=1)
    assert stats["ppg"] == pytest.approx(4 / 3)
    assert stats["fts_pct"] == pytest.approx(1 / 3)


def test_aggregate_xg_averages() -> None:
    matches = [
        _match(1, 1, 2, 2, 0, xg=(1.8, 0.3)),
        _match(2, 1, 2, 1, 1, xg=(1.2, 1.1)),
    ]
    stats = _aggregate(matches, team_id=1)
    assert stats["xgf"] == pytest.approx((1.8 + 1.2) / 2)
    assert stats["xga"] == pytest.approx((0.3 + 1.1) / 2)


# ── FormProvider ──────────────────────────────────────────────────────────────


def test_form_no_history_returns_zero_ppg() -> None:
    provider = FormProvider(windows=(5,))
    target = _match(99, home_id=1, away_id=2, home_goals=None, away_goals=None, offset_days=50)
    feat = provider.compute(target, [])
    assert feat["home_ppg_5"] == 0.0
    assert feat["away_ppg_5"] == 0.0


def test_form_window_caps_lookback() -> None:
    # Team 1 has 8 wins before the target — window=5 should only see 5
    history = [
        _match(i, home_id=1, away_id=2, home_goals=1, away_goals=0, offset_days=i)
        for i in range(8)
    ]
    target = _match(99, 1, 3, None, None, offset_days=50)
    feat = FormProvider(windows=(5,)).compute(target, history)
    assert feat["home_ppg_5"] == pytest.approx(3.0)  # 5 wins out of 5


def test_form_days_rest_computed() -> None:
    history = [_match(1, 1, 2, 1, 0, offset_days=0)]
    target = _match(2, 1, 2, None, None, offset_days=7)
    feat = FormProvider(windows=(5,)).compute(target, history)
    assert feat["home_days_rest"] == pytest.approx(7.0)


def test_form_days_rest_default_when_no_history() -> None:
    target = _match(1, 1, 2, None, None, offset_days=0)
    feat = FormProvider(windows=(5,)).compute(target, [])
    assert feat["home_days_rest"] == pytest.approx(7.0)
    assert feat["away_days_rest"] == pytest.approx(7.0)


# ── H2HProvider ───────────────────────────────────────────────────────────────


def test_h2h_no_history_returns_nan() -> None:
    provider = H2HProvider()
    target = _match(99, 1, 2, None, None)
    feat = provider.compute(target, [])
    assert feat["h2h_count"] == 0.0
    assert math.isnan(feat["h2h_home_win_ratio"])


def test_h2h_counts_both_fixture_directions() -> None:
    # Previous meetings: 1 played at home (won), 1 played away (drew)
    history = [
        _match(1, home_id=1, away_id=2, home_goals=2, away_goals=0, offset_days=0),
        _match(2, home_id=2, away_id=1, home_goals=1, away_goals=1, offset_days=7),
    ]
    target = _match(99, 1, 2, None, None, offset_days=100)
    feat = H2HProvider().compute(target, history)
    assert feat["h2h_count"] == 2.0
    # From team-1's perspective: 1 win (match 1) + 1 draw (match 2) as away → draw
    assert feat["h2h_home_win_ratio"] == pytest.approx(0.5)
    assert feat["h2h_draw_ratio"] == pytest.approx(0.5)
    assert feat["h2h_away_win_ratio"] == pytest.approx(0.0)


def test_h2h_window_limits_count() -> None:
    history = [
        _match(i, 1, 2, 1, 0, offset_days=i * 7)
        for i in range(15)
    ]
    target = _match(99, 1, 2, None, None, offset_days=200)
    feat = H2HProvider(window=10).compute(target, history)
    assert feat["h2h_count"] == 10.0


# ── StrengthProvider ──────────────────────────────────────────────────────────


def test_strength_below_min_returns_one() -> None:
    provider = StrengthProvider(min_league_matches=5)
    target = _match(99, 1, 2, None, None, offset_days=50)
    # Only 2 matches in history — below minimum
    history = [
        _match(1, 1, 2, 2, 0, offset_days=0),
        _match(2, 3, 4, 1, 1, offset_days=1),
    ]
    feat = provider.compute(target, history)
    assert feat["home_attack"] == pytest.approx(1.0)
    assert feat["away_attack"] == pytest.approx(1.0)


def test_strength_above_average_attack() -> None:
    # 5 matches → total goals = 2+2+1+0+0 = 5
    # league_avg per team per match = 5 / (2*5) = 0.5
    # Team 1 gf per game = (2+1)/2 = 1.5 → attack = 1.5/0.5 = 3.0
    history = [
        _match(1, 1, 2, 2, 0, offset_days=0),
        _match(2, 1, 3, 1, 1, offset_days=7),
        _match(3, 2, 3, 0, 1, offset_days=1),
        _match(4, 2, 3, 0, 0, offset_days=2),
        _match(5, 3, 4, 0, 0, offset_days=3),
    ]
    target = _match(99, 1, 2, None, None, offset_days=50)
    feat = StrengthProvider(window=10, min_league_matches=5).compute(target, history)
    assert feat["home_attack"] == pytest.approx(3.0, rel=1e-3)


# ── FeatureBuilder (integration) ──────────────────────────────────────────────


def test_builder_output_shape() -> None:
    matches = [
        _match(i, home_id=1, away_id=2, home_goals=i % 3, away_goals=(i + 1) % 3, offset_days=i * 7)
        for i in range(10)
    ]
    df = FeatureBuilder().build(matches)
    assert len(df) == 10
    assert "elo_home" in df.columns
    assert "home_ppg_5" in df.columns
    assert "h2h_count" in df.columns
    assert "result" in df.columns


def test_builder_target_columns_populated() -> None:
    matches = [
        _match(1, 1, 2, 2, 1, offset_days=0),
        _match(2, 1, 2, 0, 0, offset_days=7),
        _match(3, 1, 2, 1, 2, offset_days=14),
    ]
    df = FeatureBuilder().build(matches)
    results = df["result"].tolist()
    assert results[0] == "H"
    assert results[1] == "D"
    assert results[2] == "A"
    assert df.loc[0, "over_25"] == 1  # 2+1 = 3 > 2.5
    assert df.loc[1, "over_25"] == 0  # 0+0 = 0
    assert df.loc[0, "btts"] == 1
    assert df.loc[1, "btts"] == 0


def test_builder_no_leakage_elo() -> None:
    """First match must use initial Elo; subsequent match sees updated Elo."""
    matches = [
        _match(1, 1, 2, 3, 0, offset_days=0),
        _match(2, 1, 2, 1, 0, offset_days=7),
    ]
    df = FeatureBuilder().build(matches)
    # First match: both teams at initial Elo (1500)
    assert df.loc[0, "elo_home"] == pytest.approx(1500.0)
    assert df.loc[0, "elo_away"] == pytest.approx(1500.0)
    # Second match: home team Elo rose after winning match 1
    assert df.loc[1, "elo_home"] > 1500.0
    assert df.loc[1, "elo_away"] < 1500.0


def test_builder_simultaneous_kickoffs_dont_see_each_other() -> None:
    """Two matches with identical kickoff times must not appear in each other's history."""
    same_time = _dt(0)
    m1 = MatchRow(1, same_time, 1, "2024-25", 1, 2, 2, 0)
    m2 = MatchRow(2, same_time, 1, "2024-25", 3, 4, 1, 1)
    df = FeatureBuilder().build([m1, m2])
    # Both rows must show elo at initial value (no prior history)
    assert df.loc[0, "elo_home"] == pytest.approx(1500.0)
    assert df.loc[1, "elo_home"] == pytest.approx(1500.0)


def test_builder_unplayed_matches_have_nan_result() -> None:
    history = [_match(1, 1, 2, 2, 0, offset_days=0)]
    future = _match(2, 1, 2, None, None, offset_days=7)
    df = FeatureBuilder().build([history[0], future])
    assert df.loc[0, "result"] == "H"
    assert df.loc[1, "result"] is None or (
        isinstance(df.loc[1, "result"], float) and math.isnan(df.loc[1, "result"])
    )
