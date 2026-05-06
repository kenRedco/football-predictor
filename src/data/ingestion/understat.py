"""Understat scraper — xG data for the top 5 European leagues.

Understat embeds match data as hex-escaped JSON in a <script> tag:
    var matchesData = JSON.parse('...')

Coverage: EPL, La Liga, Serie A, Bundesliga, Ligue 1.
understat_code in leagues.yaml: EPL, La_liga, Serie_A, Bundesliga, Ligue_1
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

from bs4 import BeautifulSoup

from src.data.ingestion.base import RateLimitedClient
from src.utils.logging import get_logger

logger = get_logger(__name__)

_BASE_URL = "https://understat.com"
# Pattern that matches all JSON.parse('...') data blobs on the page
_DATA_RE = re.compile(r"var\s+(\w+Data)\s*=\s*JSON\.parse\('(.+?)'\)\s*;", re.DOTALL)


def _decode_blob(raw: str) -> Any:
    """Decode a hex-escaped JSON string embedded in Understat's JS."""
    # The string uses \\x hex escapes — encode to latin-1 then decode unicode_escape
    try:
        decoded = raw.encode("latin-1").decode("unicode_escape")
        return json.loads(decoded)
    except (UnicodeDecodeError, json.JSONDecodeError):
        # Fallback: replace literal \x sequences manually
        unescaped = raw.encode().decode("unicode_escape")
        return json.loads(unescaped)


class UnderstatScraper(RateLimitedClient):
    def __init__(self, transport: Any = None) -> None:
        super().__init__(base_url=_BASE_URL, transport=transport)

    async def get_league_matches(self, league_code: str, season_year: int) -> list[dict[str, Any]]:
        """Fetch all matches with xG for a league season.

        Args:
            league_code: Understat URL slug — 'EPL', 'La_liga', 'Serie_A',
                         'Bundesliga', 'Ligue_1'.
            season_year: four-digit start year, e.g. 2024.

        Returns:
            List of dicts with keys: id, h_team, a_team, h_goals, a_goals,
            h_xg, a_xg, datetime, isResult.
        """
        html = await self._fetch_html(f"/league/{league_code}/{season_year}")
        return self._extract_matches(html)

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------

    async def _fetch_html(self, path: str) -> str:
        assert self._client is not None
        import asyncio

        await asyncio.sleep(self.delay)
        resp = await self._client.get(path)
        resp.raise_for_status()
        return resp.text

    @staticmethod
    def _extract_matches(html: str) -> list[dict[str, Any]]:
        soup = BeautifulSoup(html, "lxml")
        blobs: dict[str, Any] = {}
        for script in soup.find_all("script"):
            text = script.string or ""
            for var_name, raw_json in _DATA_RE.findall(text):
                try:
                    blobs[var_name] = _decode_blob(raw_json)
                except Exception as exc:
                    logger.warning("understat_parse_error", var=var_name, error=str(exc))

        raw_matches: list[dict[str, Any]] = blobs.get("matchesData", [])
        results: list[dict[str, Any]] = []

        for m in raw_matches:
            results.append(
                {
                    "external_id": str(m.get("id", "")),
                    "h_team": m.get("h", {}).get("title", ""),
                    "a_team": m.get("a", {}).get("title", ""),
                    "h_goals": _int_or_none(m.get("goals", {}).get("h")),
                    "a_goals": _int_or_none(m.get("goals", {}).get("a")),
                    "h_xg": _float_or_none(m.get("xG", {}).get("h")),
                    "a_xg": _float_or_none(m.get("xG", {}).get("a")),
                    "is_result": bool(m.get("isResult", False)),
                    "kickoff_utc": _parse_understat_dt(str(m.get("datetime", ""))),
                }
            )

        return results


def _int_or_none(val: Any) -> int | None:
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _float_or_none(val: Any) -> float | None:
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _parse_understat_dt(dt_str: str) -> datetime | None:
    """Parse Understat's 'YYYY-MM-DD HH:MM:SS' UTC string."""
    try:
        return datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return None
