"""fp — Football Predictor CLI.

Usage:
    fp status
    fp fetch EPL 2024-25
    fp features [EPL 2024-25 | --all]
    fp train [EPL 2024-25 | --all]
    fp predict EPL 2024-25
    fp upcoming [--league EPL] [--days 7]
    fp results [--league EPL] [--last 20]
    fp picks [--league EPL] [--min-prob 0.50]
    fp backtest [EPL 2024-25] [--model ensemble]
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console

# Ensure project root is on sys.path when invoked as `fp` entry-point
_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.settings import settings  # noqa: E402
from src.app.display import console, results_table, status_panel, strong_picks_table, upcoming_table  # noqa: E402
from src.app.queries import db_status, recent_results, seasons_with_upcoming, upcoming_with_predictions  # noqa: E402
from src.data.storage.database import get_session  # noqa: E402

app = typer.Typer(
    name="fp",
    help="Football Predictor — fetch, train, and display match predictions.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)

_DEFAULT_MODEL = str(_ROOT / "models" / "ensemble_all.joblib")


# ── status ────────────────────────────────────────────────────────────────────


@app.command()
def status() -> None:
    """Show a summary of what is currently in the database."""
    with get_session() as session:
        info = db_status(session)
    console.print(status_panel(info))


# ── fetch ─────────────────────────────────────────────────────────────────────


@app.command()
def fetch(
    league_code: str = typer.Argument(..., help="e.g. EPL, LALIGA, SERIEA"),
    season: int = typer.Argument(..., help="Season start year, e.g. 2024"),
) -> None:
    """Fetch one league-season from football-data.org and store it in the DB."""
    from scripts.init_db import init_db
    from scripts.seed_leagues import main as seed
    from src.data.pipeline import ingest_fd_season
    from sqlalchemy import select
    from src.data.storage.models import League

    _FD = {"EPL": "PL", "LALIGA": "PD", "SERIEA": "SA", "BUNDESLIGA": "BL1", "LIGUE1": "FL1"}
    if league_code not in _FD:
        console.print(f"[red]Unknown league '{league_code}'. Choose from: {list(_FD)}[/red]")
        raise typer.Exit(1)

    init_db()
    seed()

    with get_session() as session:
        league = session.execute(
            select(League).where(League.code == league_code)
        ).scalar_one_or_none()
        if league is None:
            console.print(f"[red]League {league_code} not in DB after seeding.[/red]")
            raise typer.Exit(1)

        console.print(f"Fetching [cyan]{league_code}[/cyan] {season} ...")
        stats = asyncio.run(ingest_fd_season(session, league, _FD[league_code], season))

    console.print(
        f"  [green]Done[/green] — "
        f"teams=[bold]{stats['teams']}[/bold]  "
        f"matches=[bold]{stats['matches']}[/bold]  "
        f"skipped={stats['skipped']}"
    )


# ── features ──────────────────────────────────────────────────────────────────


@app.command()
def features(
    league_code: Annotated[Optional[str], typer.Argument()] = None,
    season: Annotated[Optional[str], typer.Argument()] = None,
    all: Annotated[bool, typer.Option("--all", help="Build for every league-season in DB")] = False,
) -> None:
    """Build feature parquets (from DB) ready for model training."""
    if all:
        sys.argv = ["build_all_features.py"]        # reset before argparse re-reads it
        from scripts.build_all_features import main
        main()
    elif league_code and season:
        sys.argv = ["build_features.py", league_code, season]
        from scripts.build_features import main
        main()
    else:
        console.print("[red]Provide LEAGUE SEASON or --all.[/red]")
        raise typer.Exit(1)


# ── train ─────────────────────────────────────────────────────────────────────


@app.command()
def train(
    league_code: Annotated[Optional[str], typer.Argument()] = None,
    season: Annotated[Optional[str], typer.Argument()] = None,
    all: Annotated[bool, typer.Option("--all", help="Train on every feature parquet")] = False,
    test_frac: float = typer.Option(0.2, "--test-frac"),
) -> None:
    """Train the ensemble model and print evaluation metrics."""
    if all:
        sys.argv = ["train_model.py", "--all", "--test-frac", str(test_frac)]
    elif league_code and season:
        sys.argv = ["train_model.py", league_code, season, "--test-frac", str(test_frac)]
    else:
        console.print("[red]Provide LEAGUE SEASON or --all.[/red]")
        raise typer.Exit(1)
    from scripts.train_model import main
    main()


# ── predict ───────────────────────────────────────────────────────────────────


@app.command()
def predict(
    league_code: Annotated[Optional[str], typer.Argument(help="e.g. EPL")] = None,
    season: Annotated[Optional[str], typer.Argument(help="e.g. 2025-26")] = None,
    all: Annotated[bool, typer.Option("--all", help="Predict every league-season with upcoming matches")] = False,
    model: str = typer.Option(_DEFAULT_MODEL, "--model", help="Path to saved .joblib model"),
    model_version: str = typer.Option("ensemble_v1", "--model-version"),
) -> None:
    """Generate predictions for upcoming matches and store them in the DB."""
    from scripts.predict import main as _predict

    def _run(lc: str, s: str) -> None:
        sys.argv = ["predict.py", lc, s, "--model", model, "--model-version", model_version]
        _predict()

    if all:
        with get_session() as session:
            pairs = seasons_with_upcoming(session)
        if not pairs:
            console.print("[yellow]No leagues with upcoming matches found.[/yellow]")
            return
        for lc, s in pairs:
            console.print(f"Predicting [cyan]{lc}[/cyan] {s} ...")
            _run(lc, s)
    elif league_code and season:
        _run(league_code, season)
    else:
        console.print("[red]Provide LEAGUE SEASON or use --all.[/red]")
        raise typer.Exit(1)


# ── upcoming ──────────────────────────────────────────────────────────────────


@app.command()
def upcoming(
    league: Annotated[Optional[str], typer.Option("--league", "-l")] = None,
    days: int = typer.Option(7, "--days", "-d", help="Look-ahead window in days"),
) -> None:
    """Show upcoming matches with probability predictions."""
    with get_session() as session:
        rows = upcoming_with_predictions(session, league_code=league, days=days)

    if not rows:
        console.print("[yellow]No upcoming matches found (run 'fp predict' first).[/yellow]")
        return

    title = f"Upcoming matches — next {days} day(s)"
    if league:
        title += f"  ({league})"
    console.print(upcoming_table(rows, title=title))
    console.print(f"  [dim]{len(rows)} match(es)[/dim]")


# ── results ───────────────────────────────────────────────────────────────────


@app.command()
def results(
    league: Annotated[Optional[str], typer.Option("--league", "-l")] = None,
    last: int = typer.Option(20, "--last", "-n", help="Number of recent matches to show"),
) -> None:
    """Show recent results vs model predictions."""
    with get_session() as session:
        rows = recent_results(session, league_code=league, last=last)

    if not rows:
        console.print("[yellow]No finished matches with predictions found.[/yellow]")
        return

    correct = [r for r in rows if r.get("correct") is True]
    predicted = [r for r in rows if r.get("predicted") is not None]
    acc_str = (
        f"  Accuracy on predicted: [bold]{len(correct)}/{len(predicted)}"
        f" ({len(correct)/len(predicted):.0%})[/bold]"
        if predicted else ""
    )

    console.print(results_table(rows))
    if acc_str:
        console.print(acc_str)


# ── picks ─────────────────────────────────────────────────────────────────────


@app.command()
def picks(
    league: Annotated[Optional[str], typer.Option("--league", "-l")] = None,
    days: int = typer.Option(7, "--days", "-d"),
    min_prob: float = typer.Option(0.50, "--min-prob", "-p", help="Minimum model confidence"),
) -> None:
    """Show upcoming matches where the model is most confident."""
    with get_session() as session:
        rows = upcoming_with_predictions(session, league_code=league, days=days)

    if not rows:
        console.print("[yellow]No upcoming matches found (run 'fp predict' first).[/yellow]")
        return

    t = strong_picks_table(rows, min_prob=min_prob)
    if t.row_count == 0:
        console.print(f"[yellow]No picks above {min_prob:.0%} confidence in next {days} days.[/yellow]")
    else:
        console.print(t)


# ── backtest ──────────────────────────────────────────────────────────────────


@app.command()
def backtest(
    league_code: Annotated[Optional[str], typer.Argument()] = None,
    season: Annotated[Optional[str], typer.Argument()] = None,
    min_train: int = typer.Option(300, "--min-train"),
    step: int = typer.Option(100, "--step"),
    model: str = typer.Option("ensemble", "--model", help="poisson | gb | ensemble"),
) -> None:
    """Run a walk-forward backtest and print calibration + betting summary."""
    argv = ["backtest.py", "--min-train", str(min_train), "--step", str(step), "--model", model]
    if league_code and season:
        argv = ["backtest.py", league_code, season] + argv[1:]
    sys.argv = argv
    from scripts.backtest import main
    main()


if __name__ == "__main__":
    app()
