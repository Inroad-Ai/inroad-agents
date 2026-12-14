from __future__ import annotations

from app.connectors.base import ServiceClient
from app.core.security.service_tokens import ServiceTokenSigner
from app.core.settings import settings

AUDIENCE = "inroad-sourcing"


class SourcingClient(ServiceClient):
    @classmethod
    def from_settings(cls) -> SourcingClient:
        return cls(
            settings.sourcing_base_url,
            AUDIENCE,
            ServiceTokenSigner.from_settings(),
            timeout=settings.http_timeout_seconds,
        )
