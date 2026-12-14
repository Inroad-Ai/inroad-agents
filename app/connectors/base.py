"""A connector is a signed client to one service plus the tools it exposes.
Every call is signed for the callee's audience and the call's scope, never
follows a redirect, and is retried only on overload (429) or gateway errors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import httpx
from tenacity import (
    AsyncRetrying,
    RetryError,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.core.security.service_tokens import TokenProvider

RETRY_STATUSES = frozenset({429, 502, 503, 504})
MAX_ATTEMPTS = 3


class ConnectorUnavailable(RuntimeError):
    """The service could not be reached or kept failing. Never carries the
    upstream body, which can echo user data or internals."""


class _Retryable(Exception):
    pass


@dataclass(frozen=True)
class ToolSpec:
    name: str
    # Shown live in Ask Inroad and run progress, e.g. "Searching our company data".
    label: str
    access: Literal["read", "write", "approval"]
    cost_unit: Literal["none", "model", "sourcing", "enrichment"]
    needs_connection: str | None = None


class ServiceClient:
    def __init__(
        self,
        base_url: str,
        audience: str,
        signer: TokenProvider,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float,
        retry_wait_seconds: float = 0.5,
    ) -> None:
        self._base_url = base_url
        self._audience = audience
        self._signer = signer
        self._client = httpx.AsyncClient(
            base_url=base_url, transport=transport, timeout=timeout, follow_redirects=False
        )
        self._wait = wait_exponential(multiplier=retry_wait_seconds, max=4)

    async def request(
        self,
        method: str,
        path: str,
        *,
        scope: str,
        json: Any = None,
        params: dict[str, Any] | None = None,
    ) -> httpx.Response:
        if not self._base_url:
            raise ConnectorUnavailable(f"{self._audience} is not configured")
        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(MAX_ATTEMPTS),
                wait=self._wait,
                retry=retry_if_exception_type((_Retryable, httpx.TransportError)),
            ):
                with attempt:
                    token = await self._signer(audience=self._audience, scope=scope)
                    response = await self._client.request(
                        method,
                        path,
                        json=json,
                        params=params,
                        headers={"Authorization": f"Bearer {token}"},
                    )
                    if response.status_code in RETRY_STATUSES:
                        raise _Retryable
                    return response
        except RetryError:
            pass
        raise ConnectorUnavailable(f"{self._audience} did not answer")

    async def aclose(self) -> None:
        await self._client.aclose()
