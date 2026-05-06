"""SofaScore JSON API client — African league coverage.

SofaScore exposes an unofficial JSON API used by their web app.
Tournament IDs in leagues.yaml (sofascore_tournament_id) were verified via:
    GET https://api.sofascore.com/api/v1/unique-tournament/{id}

To find a tournament ID for a new league:
    1. Open the league page on sofascore.com in a browser
    2. Open DevTools → Network → filter 'unique-tournament'
    3. Read the numeric ID from the request URL

Season IDs are fetched automatically from the tournament's season list.
"""
from __future__ import annotations

from typing import Any

from src.data.ingestion.base import RateLimitedClient
from src.utils.logging import get_logger

logger = get_logger(__name__)

_BASE_URL = "https://api.sofascore.com/api/v1"
_HEADERS = {
    # SofaScore's API requires Accept header; User-Agent is set by base class
    "Accept": "application/json",
    "Referer": "https://www.sofascore.com/",
}
_PAGE_SIZE = 10  # events returned per page (SofaScore's default)


class SofaScoreScraper(RateLimitedClient):
    def __init__(self, transport: Any = None) -> None:
        super().__init__(
            base_url=_BASE_URL,
            headers=_HEADERS,
            transport=transport,
        )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    async def get_current_season_id(self, tournament_id: int) -> int:
        """Return the season ID for the currently active season."""
        data: dict[str, Any] = await self.get(
            f"/unique-tournament/{tournament_id}/seasons"
        )
        seasons: list[dict[str, Any]] = data.get("seasons", [])
        if not seasons:
            raise ValueError(f"No seasons found for tournament {tournament_id}")
        # Seasons are returned newest-first
        return int(seasons[0]["id"])

    async def get_season_events(
        self,
        tournament_id: int,
        season_id: int,
        max_pages: int = 20,
    ) -> list[dict[str, Any]]:
        """Fetch all events (matches) for a tournament season.

        Paginates through /events/last/{page} until hasNextPage is False.
        """
        all_events: list[dict[str, Any]] = []
        for page in range(max_pages):
            data: dict[str, Any] = await self.get(
                f"/unique-tournament/{tournament_id}/season/{season_id}/events/last/{page}"
            )
            events: list[dict[str, Any]] = data.get("events", [])
            all_events.extend(events)
            if not data.get("hasNextPage", False):
                break
        logger.info(
            "sofascore_events_fetched",
            tournament_id=tournament_id,
            season_id=season_id,
            total=len(all_events),
        )
        return all_events

    async def get_tournament_info(self, tournament_id: int) -> dict[str, Any]:
        """Return tournament metadata (name, country, etc.)."""
        data: dict[str, Any] = await self.get(f"/unique-tournament/{tournament_id}")
        result: dict[str, Any] = data.get("uniqueTournament", data)
        return result
