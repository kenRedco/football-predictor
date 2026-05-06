"""Generate probability predictions for upcoming matches and store them in the DB.

Usage:
    uv run python scripts/predict.py EPL 2024-25 \\
        --model models/ensemble_EPL_2024_25.joblib
"""
import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select

from src.data.storage.database import get_session
from src.data.storage.models import League, Prediction
from src.features.builder import FeatureBuilder
from src.features.loader import load_league_matches
from src.models.base import BasePredictor


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict upcoming matches")
    parser.add_argument("league_code", help="e.g. EPL")
    parser.add_argument("season", help="e.g. 2024-25")
    parser.add_argument("--model", required=True, help="Path to saved .joblib model")
    parser.add_argument("--model-version", default="ensemble_v1")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Model file not found: {model_path}")
        return

    print(f"Loading model from {model_path} ...")
    model = BasePredictor.load(model_path)

    with get_session() as session:
        league = session.execute(
            select(League).where(League.code == args.league_code)
        ).scalar_one_or_none()

        if league is None:
            print(f"League '{args.league_code}' not found. Run seed_leagues.py first.")
            return

        matches = load_league_matches(session, int(league.id), args.season)  # type: ignore[arg-type]

    if not matches:
        print("No matches found.")
        return

    # Build features for ALL matches (history + upcoming) so Elo etc. is correct
    df = FeatureBuilder().build(matches)

    # Predict only unplayed matches
    upcoming = df[df["home_goals"].isna()].copy()
    if upcoming.empty:
        print("No upcoming matches to predict.")
        return

    print(f"Predicting {len(upcoming)} upcoming matches ...")
    probs = model.predict_proba(upcoming)
    now = datetime.now(tz=timezone.utc)

    with get_session() as session:
        for pos, (idx, row) in enumerate(upcoming.iterrows()):
            p = probs.iloc[pos]
            session.add(
                Prediction(
                    match_id=int(row["match_id"]),
                    model_version=args.model_version,
                    prob_home=float(p["prob_home"]),
                    prob_draw=float(p["prob_draw"]),
                    prob_away=float(p["prob_away"]),
                    prob_over_25=float(p["prob_over_25"]),
                    prob_btts=float(p["prob_btts"]),
                    generated_at=now,
                )
            )

    print(f"Stored {len(upcoming)} predictions (model_version='{args.model_version}').")


if __name__ == "__main__":
    main()
