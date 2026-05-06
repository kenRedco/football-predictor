"""Rich-formatted display helpers for the CLI."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

console = Console(highlight=True, emoji=True)

# ── Colour helpers ────────────────────────────────────────────────────────────


def _pct(val: float | None, highlight_above: float = 0.0) -> Text:
    if val is None:
        return Text("  —  ", style="dim")
    s = f"{val:.0%}"
    if val >= highlight_above > 0:
        return Text(s, style="bold green")
    if val >= 0.5:
        return Text(s, style="green")
    if val >= 0.35:
        return Text(s, style="yellow")
    return Text(s, style="dim")


def _result_style(actual: str, predicted: str | None, correct: bool | None) -> tuple[str, str]:
    """Return (result_str, style)."""
    if correct is True:
        return actual, "bold green"
    if correct is False:
        return actual, "red"
    return actual, "white"


# ── Tables ────────────────────────────────────────────────────────────────────


def upcoming_table(rows: list[dict[str, Any]], title: str = "Upcoming Matches") -> Table:
    t = Table(title=title, box=box.ROUNDED, show_lines=False, highlight=True, expand=False)
    t.add_column("Lg", style="cyan", no_wrap=True)
    t.add_column("Kickoff", style="dim", no_wrap=True)
    t.add_column("Home", style="white", max_width=18, overflow="ellipsis", no_wrap=True)
    t.add_column("Away", style="white", max_width=18, overflow="ellipsis", no_wrap=True)
    t.add_column("P(H)", justify="right", no_wrap=True)
    t.add_column("P(D)", justify="right", no_wrap=True)
    t.add_column("P(A)", justify="right", no_wrap=True)
    t.add_column("O/U", justify="right", no_wrap=True)
    t.add_column("BTTS", justify="right", no_wrap=True)
    t.add_column("Pick", justify="center", no_wrap=True)

    for r in rows:
        ph = r.get("prob_home")
        pd_ = r.get("prob_draw")
        pa = r.get("prob_away")

        pick = Text("—", style="dim")
        if ph is not None and pd_ is not None and pa is not None:
            best_p = max(ph, pd_, pa)
            best_k = "H" if ph == best_p else ("D" if pd_ == best_p else "A")
            style = "bold green" if best_p >= 0.5 else "yellow"
            pick = Text(best_k, style=style)

        ko = r["kickoff_utc"]
        ko_str = ko.strftime("%a %d %b %H:%M") if isinstance(ko, datetime) else str(ko)[:16]

        t.add_row(
            r["league"],
            ko_str,
            r["home"],
            r["away"],
            _pct(ph),
            _pct(pd_),
            _pct(pa),
            _pct(r.get("prob_over_25")),
            _pct(r.get("prob_btts")),
            pick,
        )
    return t


def results_table(rows: list[dict[str, Any]], title: str = "Recent Results") -> Table:
    t = Table(title=title, box=box.ROUNDED, show_lines=False)
    t.add_column("League", style="cyan", no_wrap=True)
    t.add_column("Date", style="dim", no_wrap=True)
    t.add_column("Match", min_width=30)
    t.add_column("Score", justify="center")
    t.add_column("Pred", justify="center")
    t.add_column("P(pred)", justify="right")
    t.add_column("OK?", justify="center")

    for r in rows:
        actual = r["actual"]
        pred = r.get("predicted")
        correct = r.get("correct")

        match_str = f"{r['home']} v {r['away']}"
        ok_str = Text("Y", style="bold green") if correct else (
            Text("N", style="red") if correct is False else Text("—", style="dim")
        )

        # probability of the predicted outcome
        p_pred: float | None = None
        if pred == "H":
            p_pred = r.get("prob_home")
        elif pred == "D":
            p_pred = r.get("prob_draw")
        elif pred == "A":
            p_pred = r.get("prob_away")

        ko = r["kickoff_utc"]
        date_str = ko.strftime("%d %b") if isinstance(ko, datetime) else str(ko)[:10]

        t.add_row(
            r["league"],
            date_str,
            match_str,
            Text(r["score"], style="bold"),
            Text(pred or "—", style="bold" if pred else "dim"),
            _pct(p_pred),
            ok_str,
        )
    return t


def strong_picks_table(rows: list[dict[str, Any]], min_prob: float = 0.50) -> Table:
    """Upcoming matches where the model is confident about one outcome."""
    t = Table(
        title=f"Strong Picks  (model confidence ≥ {min_prob:.0%})",
        box=box.ROUNDED,
    )
    t.add_column("League", style="cyan")
    t.add_column("Kickoff", style="dim")
    t.add_column("Match", min_width=30)
    t.add_column("Pick", justify="center")
    t.add_column("Confidence", justify="right")
    t.add_column("O/U2.5", justify="right")
    t.add_column("BTTS", justify="right")

    for r in rows:
        ph = r.get("prob_home") or 0.0
        pd_ = r.get("prob_draw") or 0.0
        pa = r.get("prob_away") or 0.0
        best_p = max(ph, pd_, pa)
        if best_p < min_prob:
            continue

        best_k = "Home" if ph == best_p else ("Draw" if pd_ == best_p else "Away")
        ko = r["kickoff_utc"]
        ko_str = ko.strftime("%a %d %b %H:%M") if isinstance(ko, datetime) else str(ko)[:16]

        t.add_row(
            r["league"],
            ko_str,
            f"{r['home']} v {r['away']}",
            Text(best_k, style="bold green"),
            _pct(best_p, highlight_above=min_prob),
            _pct(r.get("prob_over_25")),
            _pct(r.get("prob_btts")),
        )
    return t


def status_panel(info: dict[str, Any]) -> Panel:
    lines = [
        f"  Leagues in DB   : {info['n_leagues']}",
        f"  Total matches   : {info['n_matches']}  "
        f"({info['n_finished']} finished, {info['n_upcoming']} upcoming)",
        f"  Predictions     : {info['n_predictions']}",
        "",
        "  League-seasons stored:",
    ]
    for code, season, n in info["seasons"]:
        lines.append(f"    {code:<12} {season}  ({n} matches)")

    return Panel(
        "\n".join(lines),
        title="[bold blue]Pipeline Status[/bold blue]",
        border_style="blue",
    )
