"""Persist and reload feature DataFrames as Parquet files."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from config.settings import settings


def _path(league_code: str, season: str, processed_dir: Path) -> Path:
    slug = season.replace("-", "_")
    return processed_dir / f"features_{league_code}_{slug}.parquet"


def save_features(
    df: pd.DataFrame,
    league_code: str,
    season: str,
    processed_dir: Path | None = None,
) -> Path:
    out_dir = processed_dir or settings.PROCESSED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    p = _path(league_code, season, out_dir)
    df.to_parquet(p, index=False)
    return p


def load_features(
    league_code: str,
    season: str,
    processed_dir: Path | None = None,
) -> pd.DataFrame:
    p = _path(league_code, season, processed_dir or settings.PROCESSED_DIR)
    return pd.read_parquet(p)
