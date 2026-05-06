"""football-data.org v4 API client.

Free tier: 10 req/min → enforce 6 s between calls.
Docs: https://www.football-data.org/documentation/quickstart
"""
from __future__ import annotations

from typing import Any

import httpx

from config.settings import settings
from src.data.ingestion.base import RateLimitedClient

_BASE_URL = "https://api.football-data.org/v4"
_FREE_TIER_DELAY = 6.0  # seconds — 10 req/min headroom


class FootballDataClient(RateLimitedClient):
    def __init__(
        self,
        api_key: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        delay_seconds: float | None = None,
    ) -> None:
        key = api_key or settings.FOOTBALL_DATA_API_KEY
        super().__init__(
            base_url=_BASE_URL,
            headers={"X-Auth-Token": key},
            delay_seconds=delay_seconds if delay_seconds is not None else _FREE_TIER_DELAY,
            transport=transport,
        )

    async def get_competition_matches(
        self,
        competition_code: str,
        season: int,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return all matches for a competition + season.

        Args:
            competition_code: football-data.org code, e.g. 'PL', 'PD'.
            season: four-digit start year, e.g. 2024 for the 2024-25 season.
            status: optional filter — 'SCHEDULED', 'FINISHED', etc.
        """
        params: dict[str, Any] = {"season": season}
        if status:
            params["status"] = status
        data: dict[str, Any] = await self.get(
            f"/competitions/{competition_code}/matches", params=params
        )
        return list(data.get("matches", []))

    async def get_competition_teams(
        self,
        competition_code: str,
        season: int,
    ) -> list[dict[str, Any]]:
        """Return all teams registered for a competition season."""
        data: dict[str, Any] = await self.get(
            f"/competitions/{competition_code}/teams", params={"season": season}
        )
        return list(data.get("teams", []))

    async def get_competition_standings(
        self,
        competition_code: str,
        season: int,
    ) -> list[dict[str, Any]]:
        """Return standings tables (TOTAL, HOME, AWAY)."""
        data: dict[str, Any] = await self.get(
            f"/competitions/{competition_code}/standings", params={"season": season}
        )
        return list(data.get("standings", []))
