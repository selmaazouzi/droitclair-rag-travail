"""Async client for the Légifrance API (PISTE), see ARCHITECTURE §7 and §7.1.

One OAuth2 token per session (valid one hour; a download takes under a minute),
a few requests at a time, and retries with exponential backoff on 429, 5xx and
network errors (the API enforces quotas).
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import date
from types import TracebackType
from typing import Any, Self, cast

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)

RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


class LegifranceError(RuntimeError):
    pass


class LegifranceClient:
    def __init__(
        self,
        *,
        api_url: str,
        oauth_url: str,
        client_id: str,
        client_secret: str,
        max_concurrency: int = 5,
        max_retries: int = 5,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._api_url = api_url.rstrip("/")
        self._token_url = f"{oauth_url.rstrip('/')}/api/oauth/token"
        self._credentials = {"client_id": client_id, "client_secret": client_secret}
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._max_retries = max_retries
        self._sleep = sleep
        self._http = httpx.AsyncClient(timeout=60.0, transport=transport)

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        if not settings.legifrance_client_id or settings.legifrance_client_secret is None:
            raise LegifranceError(
                "LEGIFRANCE_CLIENT_ID / LEGIFRANCE_CLIENT_SECRET are not set (see .env.example)."
            )
        return cls(
            api_url=settings.legifrance_api_url,
            oauth_url=settings.legifrance_oauth_url,
            client_id=settings.legifrance_client_id,
            client_secret=settings.legifrance_client_secret.get_secret_value(),
        )

    async def __aenter__(self) -> Self:
        response = await self._http.post(
            self._token_url,
            data={"grant_type": "client_credentials", "scope": "openid", **self._credentials},
        )
        if response.status_code != 200:
            await self._http.aclose()
            # The body never contains the secret; it is safe to surface.
            raise LegifranceError(
                f"OAuth token request failed: HTTP {response.status_code} {response.text[:200]}"
            )
        self._http.headers["Authorization"] = f"Bearer {response.json()['access_token']}"
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self._http.aclose()

    async def table_of_contents(self, text_id: str, on: date) -> dict[str, Any]:
        """Structure of a code (sections and article ids, without article text)."""
        body = {"textId": text_id, "date": on.isoformat(), "nature": "CODE"}
        return await self._post("/consult/legi/tableMatieres", body)

    async def get_article(self, article_id: str) -> dict[str, Any]:
        """One article version, by its LEGIARTI version id."""
        payload = await self._post("/consult/getArticle", {"id": article_id})
        if not isinstance(payload.get("article"), dict):
            raise LegifranceError(f"No article in response for {article_id}")
        return payload

    async def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        async with self._semaphore:
            for attempt in range(self._max_retries + 1):
                try:
                    response = await self._http.post(f"{self._api_url}{path}", json=body)
                except httpx.TransportError as exc:
                    error = f"{type(exc).__name__}: {exc}"
                else:
                    if response.status_code == 200:
                        return cast(dict[str, Any], response.json())
                    if response.status_code not in RETRYABLE_STATUS:
                        raise LegifranceError(
                            f"POST {path} -> HTTP {response.status_code}: {response.text[:300]}"
                        )
                    error = f"HTTP {response.status_code}"
                if attempt == self._max_retries:
                    break
                delay = 0.5 * 2**attempt
                logger.warning("POST %s: %s, retry %d in %.1fs", path, error, attempt + 1, delay)
                await self._sleep(delay)
        raise LegifranceError(f"POST {path} failed after {self._max_retries + 1} attempts: {error}")
