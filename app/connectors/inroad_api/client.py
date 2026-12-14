from __future__ import annotations

from app.connectors.base import ServiceClient
from app.core.security.service_tokens import ServiceTokenSigner
from app.core.settings import settings

AUDIENCE = "inroad-api"


class InroadApiClient(ServiceClient):
    @classmethod
    def from_settings(cls) -> InroadApiClient:
        return cls(
            settings.inroad_api_base_url,
            AUDIENCE,
            ServiceTokenSigner.from_settings(),
            timeout=settings.http_timeout_seconds,
        )
