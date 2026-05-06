"""football-data.org client tests — mocked HTTP transport, no network."""
from __future__ import annotations

from typing import Any

import httpx
import pytest

from src.data.ingestion.football_data import FootballDataClient

# ── Fixtures ──────────────────────────────────────────────────────────────────

_MATCHES_PAYLOAD: dict[str, Any] = {
    "count": 2,
    "matches": [
        {
            "id": 111111,
            "utcDate": "2024-08-16T19:00:00Z",
            "status": "FINISHED",
            "matchday": 1,
            "homeTeam": {"id": 57, "name": "Arsenal FC"},
            "awayTeam": {"id": 61, "name": "Wolverhampton Wanderers FC"},
            "score": {"fullTime": {"home": 2, "away": 0}, "halfTime": {"home": 1, "away": 0}},
        },
        {
            "id": 111112,
            "utcDate": "2024-08-17T14:00:00Z",
            "status": "SCHEDULED",
            "matchday": 1,
            "homeTeam": {"id": 62, "name": "Chelsea FC"},
            "awayTeam": {"id": 63, "name": "Manchester City FC"},
            "score": {"fullTime": {"home": None, "away": None}},
        },
    ],
}

_TEAMS_PAYLOAD: dict[str, Any] = {
    "teams": [
        {"id": 57, "name": "Arsenal FC", "shortName": "Arsenal", "founded": 1886},
        {"id": 61, "name": "Wolverhampton Wanderers FC", "shortName": "Wolves", "founded": 1877},
    ]
}

_STANDINGS_PAYLOAD: dict[str, Any] = {
    "standings": [
        {
            "stage": "REGULAR_SEASON",
            "type": "TOTAL",
            "table": [
                {
                    "position": 1,
                    "team": {"id": 57, "name": "Arsenal FC"},
                    "points": 6,
                    "playedGames": 2,
                }
            ],
        }
    ]
}


class _MockTransport(httpx.AsyncBaseTransport):
    """Return pre-canned responses; matches on path + parsed query params."""

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        params = dict(request.url.params)

        if path == "/v4/competitions/PL/matches":
            if params.get("status") == "FINISHED":
                return httpx.Response(
                    200, json={"count": 1, "matches": [_MATCHES_PAYLOAD["matches"][0]]}
                )
            return httpx.Response(200, json=_MATCHES_PAYLOAD)

        if path == "/v4/competitions/PL/teams":
            return httpx.Response(200, json=_TEAMS_PAYLOAD)

        if path == "/v4/competitions/PL/standings":
            return httpx.Response(200, json=_STANDINGS_PAYLOAD)

        return httpx.Response(404, json={"message": "Not found in mock"})


def _client() -> FootballDataClient:
    return FootballDataClient(
        api_key="test-key",
        transport=_MockTransport(),
        delay_seconds=0.0,  # skip rate-limit sleep in tests
    )


# ── Tests ─────────────────────────────────────────────────────────────────────


async def test_get_matches_returns_list() -> None:
    async with _client() as c:
        matches = await c.get_competition_matches("PL", 2024)
    assert len(matches) == 2
    assert matches[0]["id"] == 111111


async def test_get_matches_with_status_filter() -> None:
    async with _client() as c:
        matches = await c.get_competition_matches("PL", 2024, status="FINISHED")
    assert len(matches) == 1
    assert matches[0]["status"] == "FINISHED"


async def test_get_teams_returns_list() -> None:
    async with _client() as c:
        teams = await c.get_competition_teams("PL", 2024)
    assert len(teams) == 2
    assert teams[0]["name"] == "Arsenal FC"
    assert teams[0]["founded"] == 1886


async def test_get_standings_returns_list() -> None:
    async with _client() as c:
        standings = await c.get_competition_standings("PL", 2024)
    assert len(standings) == 1
    assert standings[0]["type"] == "TOTAL"


async def test_client_raises_on_404() -> None:
    async with _client() as c:
        with pytest.raises(httpx.HTTPStatusError):
            await c.get("/competitions/UNKNOWN/matches")


async def test_client_sets_auth_header() -> None:
    """Verify the X-Auth-Token header is forwarded."""
    captured: list[httpx.Request] = []

    class _CapturingTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200, json={"matches": []})

    async with FootballDataClient(
        api_key="my-secret", transport=_CapturingTransport(), delay_seconds=0.0
    ) as c:
        await c.get_competition_matches("PL", 2024)

    assert len(captured) == 1
    assert captured[0].headers.get("x-auth-token") == "my-secret"
