"""A connector is a signed client to one service plus the tools it exposes.
Every call is signed for the callee's audience and the call's scope, never
follows a redirect, and is retried only on overload (429) or gateway errors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import httpx
from httpx import USE_CLIENT_DEFAULT
from tenacity import (
    AsyncRetrying,
    RetryError,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.core.security.service_tokens import TokenProvider
from app.observability import redact
from app.observability.recorder import step

# A gateway error or a read timeout can arrive after the callee acted, so only
# idempotent calls retry on them. 429, 503 and a failed connect mean the
# request was never processed, so every call may retry on those.
RETRY_STATUSES = frozenset({429, 502, 503, 504})
NOT_PROCESSED_STATUSES = frozenset({429, 503})
IDEMPOTENT_METHODS = frozenset({"GET", "HEAD", "PUT", "DELETE", "OPTIONS"})
MAX_ATTEMPTS = 3


class ConnectorUnavailable(RuntimeError):
    """The service could not be reached or kept failing. Never carries the
    upstream body, which can echo user data or internals; only its status."""

    def __init__(self, message: str, *, status: int | None = None, code: str = "") -> None:
        super().__init__(message)
        self.status = status
        # The callee's error code, safe to act on; never its message.
        self.code = code


class _Retryable(Exception):
    pass


@dataclass(frozen=True)
class ToolSpec:
    name: str
    # Shown live in Ask Introlee and run progress, e.g. "Searching our company data".
    label: str
    access: Literal["read", "write", "approval"]
    cost_unit: Literal["none", "model", "sourcing", "enrichment"]
    needs_connection: str | None = None


def _check_path(path: str) -> None:
    """An absolute or protocol-relative URL would replace base_url and send our
    signed token to another host; paths may be built from model output."""
    if not path.startswith("/") or path.startswith("//") or "/../" in f"{path}/":
        raise ValueError("path must be a relative service path starting with a single /")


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
        idempotent: bool | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> httpx.Response:
        """`idempotent=True` for a POST the callee de-duplicates (e.g. by request id).
        `timeout` replaces the client's own for this one call."""
        # Saved as a step of the current job (app/observability): where it went, what it
        # sent and what came back, with secret fields hidden and long data cut. A read of a
        # person's model key keeps only a note, never the answer.
        async with step(
            "data_call",
            f"{self._audience} {method.upper()} {path}",
            input=lambda: redact.sent(params, json),
        ) as call:
            response = await self._send(
                method,
                path,
                scope=scope,
                json=json,
                params=params,
                idempotent=idempotent,
                headers=headers,
                timeout=timeout,
            )
            call.output = lambda: redact.got_back(
                response, model_key=redact.reads_model_key(path, scope)
            )
            if response.status_code >= 400:
                call.failed = f"http_{response.status_code}"
            return response

    async def _send(
        self,
        method: str,
        path: str,
        *,
        scope: str,
        json: Any,
        params: dict[str, Any] | None,
        idempotent: bool | None,
        headers: dict[str, str] | None,
        timeout: float | None,
    ) -> httpx.Response:
        _check_path(path)
        if not self._base_url:
            raise ConnectorUnavailable(f"{self._audience} is not configured")
        safe = method.upper() in IDEMPOTENT_METHODS if idempotent is None else idempotent
        retry_statuses = RETRY_STATUSES if safe else NOT_PROCESSED_STATUSES
        retry_errors: tuple[type[Exception], ...] = (
            (httpx.TransportError,) if safe else (httpx.ConnectError, httpx.ConnectTimeout)
        )
        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(MAX_ATTEMPTS),
                wait=self._wait,
                retry=retry_if_exception_type((_Retryable, *retry_errors)),
            ):
                with attempt:
                    token = await self._signer(audience=self._audience, scope=scope)
                    response = await self._client.request(
                        method,
                        path,
                        json=json,
                        params=params,
                        headers={**(headers or {}), "Authorization": f"Bearer {token}"},
                        timeout=USE_CLIENT_DEFAULT if timeout is None else timeout,
                    )
                    if response.status_code in retry_statuses:
                        raise _Retryable
                    return response
        except (RetryError, httpx.TransportError):
            pass
        raise ConnectorUnavailable(f"{self._audience} did not answer")

    async def aclose(self) -> None:
        await self._client.aclose()
