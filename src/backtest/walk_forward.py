"""Walk-forward cross-validation engine.

Sorts all matches globally by kickoff_utc, then slides a growing training
window forward in steps, retraining the model from scratch each time so
every prediction is strictly out-of-sample.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from src.models.base import BasePredictor
from src.models.evaluation import evaluate


def walk_forward(
    df: pd.DataFrame,
    predictor_factory: Callable[[], BasePredictor],
    min_train: int = 300,
    step: int = 100,
    verbose: bool = True,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run walk-forward CV on a completed-match feature DataFrame.

    Args:
        df:                 Feature DataFrame (from FeatureBuilder / parquet).
                            Must contain 'result', 'over_25', 'btts'.
        predictor_factory:  Zero-argument callable that returns a fresh
                            (unfitted) BasePredictor instance.
        min_train:          Minimum rows required before first prediction window.
        step:               Number of matches per prediction window.
        verbose:            Print per-window progress.

    Returns:
        predictions:    All out-of-sample predictions concatenated.
        window_metrics: List of per-window metric dicts (for trend analysis).
    """
    sorted_df = (
        df[df["result"].notna()]
        .sort_values("kickoff_utc")
        .reset_index(drop=True)
    )
    n = len(sorted_df)

    if n < min_train + step:
        raise ValueError(
            f"Need at least {min_train + step} completed matches, got {n}. "
            f"Reduce min_train or step, or add more data."
        )

    window_starts = range(min_train, n - step + 1, step)
    n_windows = len(list(window_starts))
    all_preds: list[pd.DataFrame] = []
    window_metrics: list[dict[str, Any]] = []

    for w_idx, start in enumerate(window_starts):
        train = sorted_df.iloc[:start]
        test = sorted_df.iloc[start : start + step]

        model = predictor_factory()
        model.fit(train)
        probs = model.predict_proba(test)

        m: dict[str, Any] = evaluate(test, probs)
        m["window"] = w_idx
        m["train_size"] = len(train)
        m["test_size"] = len(test)
        m["kickoff_min"] = str(test["kickoff_utc"].min())[:10]
        m["kickoff_max"] = str(test["kickoff_utc"].max())[:10]
        window_metrics.append(m)

        meta_cols = [c for c in ["match_id", "kickoff_utc", "league_id", "season",
                                  "result", "over_25", "btts"] if c in test.columns]
        pred_df = pd.concat(
            [test[meta_cols].reset_index(drop=True), probs.reset_index(drop=True)],
            axis=1,
        )
        all_preds.append(pred_df)

        if verbose and ((w_idx + 1) % 5 == 0 or w_idx == n_windows - 1):
            print(
                f"  window {w_idx+1:3d}/{n_windows}  "
                f"train={len(train):4d}  test={len(test):3d}  "
                f"RPS={m['1x2_rps']:.4f}  "
                f"{m['kickoff_min']} .. {m['kickoff_max']}"
            )

    return pd.concat(all_preds, ignore_index=True), window_metrics
