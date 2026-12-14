"""Our own company data in inroad-sourcing: search, company records, open jobs.
Public data only; no user id is ever sent. Scope research:read."""

from __future__ import annotations

from typing import Any

from app.connectors.base import ConnectorUnavailable
from app.connectors.sourcing.client import SourcingClient

READ = "research:read"


class Sourcing:
    def __init__(self, client: SourcingClient) -> None:
        self._client = client

    async def _get(self, path: str, params: dict[str, Any]) -> Any:
        response = await self._client.request(
            "GET", path, scope=READ, params={k: v for k, v in params.items() if v not in (None, "")}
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
