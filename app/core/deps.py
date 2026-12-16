"""Builds the connector clients for one run or turn, from settings."""

from __future__ import annotations

from dataclasses import dataclass

from app.connectors.inroad_api.client import InroadApiClient
from app.connectors.inroad_api.tools import InroadApi
from app.connectors.sourcing.client import SourcingClient
from app.connectors.sourcing.tools import Sourcing
from app.llm.api_keys import ApiKeyResolver


@dataclass
class Tools:
    api: InroadApi
    sourcing: Sourcing
    keys: ApiKeyResolver
    _clients: tuple[InroadApiClient, SourcingClient]

    async def aclose(self) -> None:
        for client in self._clients:
            await client.aclose()


def build_tools(capability: str | None = None) -> Tools:
    api_client = InroadApiClient.from_settings()
    sourcing_client = SourcingClient.from_settings()
    api = InroadApi(api_client, capability)
    return Tools(
        api=api,
        sourcing=Sourcing(sourcing_client),
        keys=ApiKeyResolver(api),
        _clients=(api_client, sourcing_client),
    )
