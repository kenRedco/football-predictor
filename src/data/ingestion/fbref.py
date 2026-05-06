"""FBref scraper — schedule + match stats.

FBref serves historical data for the top 5 European leagues including xG.
Rate-limit: be polite, use REQUEST_DELAY_SECONDS (default 2 s).

FBref league IDs (fbref_id in leagues.yaml):
  EPL=9, La Liga=12, Serie A=11, Bundesliga=20, Ligue 1=13
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any

import pandas as pd
from bs4 import BeautifulSoup

from src.data.ingestion.base import RateLimitedClient
from src.utils.logging import get_logger

logger = get_logger(__name__)

_BASE_URL = "https://fbref.com"

# Columns in FBref schedule tables; may shift across seasons — verify periodically
_SCORE_RE = re.compile(r"(\d+)[–\-](\d+)")


class FBrefScraper(RateLimitedClient):
    def __init__(self, transport: Any = None) -> None:
        super().__init__(
            base_url=_BASE_URL,
            headers={"Accept-Language": "en-US,en;q=0.9"},
            transport=transport,
        )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    async def get_schedule_html(self, fbref_id: int, season: str) -> str:
        """Return raw HTML of the schedule page for a given season.

        Args:
            fbref_id: FBref numeric league ID (e.g. 9 for EPL).
            season: season string in FBref format, e.g. '2024-2025'.
        """
        path = f"/en/comps/{fbref_id}/{season}/schedule"
        raw: str = await self._get_text(path)
        return raw

    def parse_schedule(self, html: str) -> list[dict[str, Any]]:
        """Parse the schedule HTML into a list of match dicts.

        Returns dicts with keys: matchday, date, home, away, home_goals,
        away_goals, home_xg, away_xg, match_report_url.
        """
        soup = BeautifulSoup(html, "lxml")
        table = soup.find("table", id=re.compile(r"sched_"))
        if table is None:
            logger.warning("fbref_schedule_table_not_found")
            return []

        rows = pd.read_html(str(table), flavor="lxml")[0]
        results: list[dict[str, Any]] = []

        for _, row in rows.iterrows():
            score_raw = str(row.get("Score", ""))
            score_match = _SCORE_RE.search(score_raw)
            home_goals = int(score_match.group(1)) if score_match else None
            away_goals = int(score_match.group(2)) if score_match else None

            def _xg(col: str) -> float | None:
                val = row.get(col)
                try:
                    return float(val)  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    return None

            results.append(
                {
                    "matchday": row.get("Wk"),
                    "date": row.get("Date"),
                    "home": row.get("Home"),
                    "away": row.get("Away"),
                    "home_goals": home_goals,
                    "away_goals": away_goals,
                    "home_xg": _xg("xG"),
                    "away_xg": _xg("xG.1"),
                    "match_report_url": None,  # populate from <a> tag if needed
                }
            )

        return [r for r in results if r["home"] and r["away"]]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _get_text(self, path: str) -> str:
        """Fetch a page and return its raw HTML text."""
        assert self._client is not None
        import asyncio

        await asyncio.sleep(self.delay)
        resp = await self._client.get(path)
        resp.raise_for_status()
        return resp.text
