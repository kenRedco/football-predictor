"""Async HTTP client with per-request rate limiting and exponential-backoff retry."""
from __future__ import annotations

import asyncio
from typing import Any

import httpx

from config.settings import settings
from src.utils.logging import get_logger

logger = get_logger(__name__)

_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
_MAX_RETRIES = 3


class RateLimitedClient:
    """Async HTTP client that sleeps `delay_seconds` before every request."""

    def __init__(
        self,
        base_url: str,
        headers: dict[str, str] | None = None,
        delay_seconds: float | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url
        self.delay = delay_seconds if delay_seconds is not None else settings.REQUEST_DELAY_SECONDS
        self._default_headers: dict[str, str] = {
            "User-Agent": settings.USER_AGENT,
            **(headers or {}),
        }
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "RateLimitedClient":
        kwargs: dict[str, Any] = {
            "base_url": self.base_url,
            "headers": self._default_headers,
            "timeout": 30.0,
            "follow_redirects": True,
        }
        if self._transport is not None:
            kwargs["transport"] = self._transport
        self._client = httpx.AsyncClient(**kwargs)
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    async def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        assert self._client is not None, "Use 'async with' to start the client"
        await asyncio.sleep(self.delay)

        last_exc: Exception | None = None
        for attempt in range(_MAX_RETRIES):
            try:
                resp = await self._client.get(path, params=params)
                if resp.status_code in _RETRY_STATUSES and attempt < _MAX_RETRIES - 1:
                    wait = 2**attempt
                    logger.warning(
                        "retrying_request",
                        path=path,
                        status=resp.status_code,
                        attempt=attempt + 1,
                        wait_seconds=wait,
                    )
                    await asyncio.sleep(wait)
                    continue
                resp.raise_for_status()
                return resp.json()
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                if attempt == _MAX_RETRIES - 1:
                    raise
                await asyncio.sleep(2**attempt)

        raise RuntimeError("Exceeded max retries") from last_exc
