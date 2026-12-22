"""Our own company data in inroad-sourcing: search, company records, open jobs.
Public data only; no user id is ever sent. Scope research:read."""

from __future__ import annotations

from typing import Any

from app.connectors.base import ConnectorUnavailable
from app.connectors.sourcing.client import SourcingClient

READ = "research:read"
# Funding rounds and investor portfolios are signals sourcing publishes.
SIGNALS = "signals:read"
# The live web through sourcing: search, read a page, keep what was found.
COLLECT = "research:collect"


# Sourcing's own fetch can hand a page to a browser read (over 15 s), and a search can
# queue up to 40 s for the provider's shared rate limit.
READ_PAGE_TIMEOUT = 45.0


class Sourcing:
    def __init__(self, client: SourcingClient) -> None:
        self._client = client

    async def _get(self, path: str, params: dict[str, Any], scope: str = READ) -> Any:
        response = await self._client.request(
            "GET",
            path,
            scope=scope,
            params={k: v for k, v in params.items() if v not in (None, "")},
        )
        if response.status_code == 404:
            return None
        if response.status_code >= 400:
            raise ConnectorUnavailable(
                f"inroad-sourcing answered {response.status_code}", status=response.status_code
            )
        return response.json()

    async def search_companies(
        self,
        *,
        q: str | None = None,
        country: str | None = None,
        hiring: bool = False,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        body = await self._get(
            "/v1/companies/search",
            {"q": q, "country": country, "hiring": str(hiring).lower(), "limit": limit},
        )
        return list(body["items"]) if body else []

    async def search_jobs(
        self,
        *,
        q: str | None = None,
        country: str | None = None,
        remote: bool = False,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        body = await self._get(
            "/v1/jobs/search",
            {"q": q, "country": country, "remote": str(remote).lower(), "limit": limit},
        )
        return list(body["items"]) if body else []

    async def company(self, domain: str) -> dict[str, Any] | None:
        result: dict[str, Any] | None = await self._get(f"/v1/companies/{domain.lower()}", {})
        return result

    async def funding_rounds(self, *, limit: int = 100) -> list[dict[str, Any]]:
        """The newest funding rounds sourcing knows of, across companies."""
        body = await self._get("/v1/funding-rounds", {"limit": limit}, scope=SIGNALS)
        return list(body["items"]) if body else []

    async def company_backers(self, domains: list[str]) -> list[dict[str, Any]]:
        """For each domain, the investors whose portfolio page lists it."""
        if not domains:
            return []
        body = await self._get("/v1/company-backers", {"domain": domains}, scope=SIGNALS)
        return list(body["items"]) if body else []

    async def _post(
        self,
        path: str,
        body: dict[str, Any],
        *,
        idempotent: bool | None = None,
        timeout: float | None = None,
    ) -> Any:
        response = await self._client.request(
            "POST", path, scope=COLLECT, json=body, idempotent=idempotent, timeout=timeout
        )
        if response.status_code >= 400:
            raise ConnectorUnavailable(
                f"inroad-sourcing answered {response.status_code}", status=response.status_code
            )
        return response.json()

    async def web_search(self, query: str, max_results: int = 8) -> dict[str, Any]:
        """{results: [{url, title, description}], unavailable}. Public pages only."""
        result: dict[str, Any] = await self._post(
            "/v1/web-search",
            {"query": query, "max_results": max_results},
            timeout=READ_PAGE_TIMEOUT,
        )
        return result

    async def read_page(self, url: str) -> dict[str, Any]:
        """{url, title, text, outcome}. Read by sourcing (robots.txt respected), kept a week."""
        result: dict[str, Any] = await self._post(
            "/v1/web-pages/read", {"url": url}, idempotent=True, timeout=READ_PAGE_TIMEOUT
        )
        return result

    async def save_findings(self, findings: list[dict[str, Any]]) -> dict[str, Any]:
        """Public facts and companies, each with its quote and page, into the shared pool."""
        result: dict[str, Any] = await self._post(
            "/v1/web-findings", {"findings": findings}, idempotent=True
        )
        return result
