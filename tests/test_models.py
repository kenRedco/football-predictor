"""Model tests — no DB, no network; uses synthetic feature DataFrames."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.models.ensemble import EnsemblePredictor
from src.models.evaluation import _rps, evaluate
from src.models.features_config import PROB_COLS
from src.models.gradient_boosting import GBPredictor
from src.models.poisson import PoissonPredictor, _match_probs

# ── Helpers ───────────────────────────────────────────────────────────────────

_RNG = np.random.default_rng(42)


def _synthetic_df(n: int = 120, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic completed-match feature DataFrame."""
    rng = np.random.default_rng(seed)
    elo_diff = rng.normal(0, 150, n)
    home_attack = rng.uniform(0.5, 2.0, n)
    away_defense = rng.uniform(0.5, 2.0, n)
    away_attack = rng.uniform(0.5, 2.0, n)
    home_defense = rng.uniform(0.5, 2.0, n)
    home_ppg_5 = rng.uniform(0.5, 3.0, n)
    away_ppg_5 = rng.uniform(0.5, 3.0, n)
    home_gf_5 = rng.uniform(0.5, 3.0, n)
    away_gf_5 = rng.uniform(0.5, 3.0, n)
    h2h_count = rng.integers(0, 10, n).astype(float)
    h2h_home_win_ratio = rng.uniform(0.0, 1.0, n)

    # Goals loosely correlated with team strength
    home_goals = np.maximum(0, (home_attack * 1.3 - away_defense * 0.8 + rng.normal(0, 0.8, n))).astype(int)
    away_goals = np.maximum(0, (away_attack * 0.9 - home_defense * 0.8 + rng.normal(0, 0.8, n))).astype(int)

    result = np.where(home_goals > away_goals, "H", np.where(home_goals < away_goals, "A", "D"))
    total = home_goals + away_goals
    over_25 = (total > 2).astype(int)
    btts = ((home_goals > 0) & (away_goals > 0)).astype(int)

    return pd.DataFrame(
        {
            "match_id": np.arange(n),
            "home_goals": home_goals,
            "away_goals": away_goals,
            "result": result,
            "over_25": over_25,
            "btts": btts,
            "total_goals": total,
            "home_attack": home_attack,
            "away_defense": away_defense,
            "away_attack": away_attack,
            "home_defense": home_defense,
            "elo_diff": elo_diff,
            "home_ppg_5": home_ppg_5,
            "away_ppg_5": away_ppg_5,
            "home_gf_5": home_gf_5,
            "away_gf_5": away_gf_5,
            "h2h_count": h2h_count,
            "h2h_home_win_ratio": h2h_home_win_ratio,
        }
    )


def _assert_valid_probs(probs: pd.DataFrame) -> None:
    assert list(probs.columns) == PROB_COLS
    assert (probs >= 0.0).all().all()
    assert (probs <= 1.0).all().all()
    row_sums = probs[["prob_home", "prob_draw", "prob_away"]].sum(axis=1)
    assert (row_sums - 1.0).abs().max() < 1e-6, "1X2 probs must sum to 1"


# ── _match_probs (Poisson math) ───────────────────────────────────────────────


def test_poisson_probs_valid_range() -> None:
    p = _match_probs(1.5, 1.2)
    for k in ("prob_home", "prob_draw", "prob_away", "prob_over_25", "prob_btts"):
        assert 0.0 <= p[k] <= 1.0, f"{k} = {p[k]} out of range"


def test_poisson_probs_1x2_sum_to_one() -> None:
    p = _match_probs(1.5, 1.2)
    assert abs(p["prob_home"] + p["prob_draw"] + p["prob_away"] - 1.0) < 1e-9


def test_poisson_strong_home_favoured() -> None:
    p = _match_probs(3.0, 0.5)
    assert p["prob_home"] > p["prob_away"]


def test_poisson_balanced_match_draw_significant() -> None:
    p = _match_probs(1.2, 1.2)
    assert p["prob_draw"] > 0.20  # draws are always a meaningful probability


def test_poisson_over_25_high_for_high_lambdas() -> None:
    p = _match_probs(2.5, 2.5)
    assert p["prob_over_25"] > 0.85


def test_poisson_btts_low_when_weak_attack() -> None:
    p = _match_probs(0.3, 0.3)
    assert p["prob_btts"] < 0.20


# ── PoissonPredictor ──────────────────────────────────────────────────────────


def test_poisson_fit_and_predict() -> None:
    df = _synthetic_df()
    model = PoissonPredictor().fit(df)
    probs = model.predict_proba(df.head(10))
    _assert_valid_probs(probs)


def test_poisson_unfitted_raises() -> None:
    with pytest.raises(RuntimeError):
        PoissonPredictor().predict_proba(_synthetic_df().head(5))


def test_poisson_no_completed_raises() -> None:
    df = _synthetic_df().copy()
    df["home_goals"] = None
    with pytest.raises(ValueError):
        PoissonPredictor().fit(df)


# ── GBPredictor ───────────────────────────────────────────────────────────────


def test_gb_fit_and_predict() -> None:
    df = _synthetic_df(n=120)
    model = GBPredictor(n_estimators=30).fit(df)  # fewer trees for speed in tests
    probs = model.predict_proba(df.head(20))
    _assert_valid_probs(probs)


def test_gb_feature_importances_shape() -> None:
    df = _synthetic_df(n=120)
    model = GBPredictor(n_estimators=30).fit(df)
    imp = model.feature_importances()
    assert "feature" in imp.columns
    assert "importance" in imp.columns
    assert len(imp) > 0


def test_gb_unfitted_raises() -> None:
    with pytest.raises(RuntimeError):
        GBPredictor().predict_proba(_synthetic_df().head(5))


def test_gb_too_few_rows_raises() -> None:
    df = _synthetic_df(n=10)
    with pytest.raises(ValueError):
        GBPredictor(n_estimators=10).fit(df)


# ── EnsemblePredictor ─────────────────────────────────────────────────────────


def test_ensemble_fit_and_predict() -> None:
    df = _synthetic_df(n=120)
    p1 = PoissonPredictor().fit(df)
    p2 = GBPredictor(n_estimators=30).fit(df)
    ens = EnsemblePredictor([p1, p2])
    probs = ens.predict_proba(df.head(20))
    _assert_valid_probs(probs)


def test_ensemble_weights_sum_normalised() -> None:
    df = _synthetic_df(n=120)
    p1 = PoissonPredictor().fit(df)
    p2 = GBPredictor(n_estimators=30).fit(df)
    # Weights [1, 3] → normalised [0.25, 0.75]
    ens = EnsemblePredictor([p1, p2], weights=[1, 3])
    assert abs(ens._weights.sum() - 1.0) < 1e-9
    assert abs(ens._weights[1] - 0.75) < 1e-9


def test_ensemble_equal_weights_averages_probs() -> None:
    df = _synthetic_df(n=120)
    p1 = PoissonPredictor().fit(df)
    p2 = PoissonPredictor().fit(df)  # identical models
    ens = EnsemblePredictor([p1, p2])
    probs_single = p1.predict_proba(df.head(10))
    probs_ens = ens.predict_proba(df.head(10))
    # Average of identical models should match the individual model
    pd.testing.assert_frame_equal(probs_single.reset_index(drop=True), probs_ens.reset_index(drop=True), atol=1e-9)


def test_ensemble_empty_raises() -> None:
    with pytest.raises(ValueError):
        EnsemblePredictor([])


def test_ensemble_negative_weights_raise() -> None:
    df = _synthetic_df(n=120)
    p = PoissonPredictor().fit(df)
    with pytest.raises(ValueError):
        EnsemblePredictor([p, p], weights=[-1, 2])


# ── evaluate ─────────────────────────────────────────────────────────────────


def _make_actuals_probs(n: int = 80) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = _synthetic_df(n)
    model = PoissonPredictor().fit(df)
    probs = model.predict_proba(df)
    return df, probs


def test_evaluate_returns_expected_keys() -> None:
    actuals, probs = _make_actuals_probs()
    m = evaluate(actuals, probs)
    for k in ("1x2_rps", "1x2_accuracy", "ou25_brier", "ou25_auc", "btts_brier", "btts_auc"):
        assert k in m, f"Missing metric: {k}"


def test_evaluate_metrics_in_valid_range() -> None:
    actuals, probs = _make_actuals_probs()
    m = evaluate(actuals, probs)
    assert 0.0 <= m["1x2_rps"] <= 1.0
    assert 0.0 <= m["1x2_accuracy"] <= 1.0
    assert 0.0 <= m["ou25_brier"] <= 1.0
    assert 0.0 <= m["ou25_auc"] <= 1.0


def test_rps_perfect_prediction_is_zero() -> None:
    oh = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    score = _rps(oh, oh)
    assert abs(score) < 1e-9


def test_rps_worst_prediction_is_high() -> None:
    oh = np.array([[1, 0, 0]], dtype=float)
    worst = np.array([[0, 0, 1]], dtype=float)
    assert _rps(oh, worst) > _rps(oh, oh)


# ── Persistence ───────────────────────────────────────────────────────────────


def test_save_and_load_roundtrip(tmp_path: Any) -> None:
    df = _synthetic_df(n=120)
    model = PoissonPredictor().fit(df)
    path = tmp_path / "model.joblib"
    model.save(path)
    loaded = PoissonPredictor.load(path)
    probs_orig = model.predict_proba(df.head(5))
    probs_loaded = loaded.predict_proba(df.head(5))
    pd.testing.assert_frame_equal(probs_orig, probs_loaded)


def test_load_wrong_type_raises(tmp_path: Any) -> None:
    import joblib
    joblib.dump({"not_a_predictor": True}, tmp_path / "bad.joblib")
    with pytest.raises(TypeError):
        PoissonPredictor.load(tmp_path / "bad.joblib")
