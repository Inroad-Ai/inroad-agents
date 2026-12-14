from __future__ import annotations

from app.connectors.base import ServiceClient
from app.core.security.service_tokens import ServiceTokenSigner
from app.core.settings import settings

AUDIENCE = "inroad-intelligence"


class IntelligenceClient(ServiceClient):
    @classmethod
    def from_settings(cls) -> IntelligenceClient:
        return cls(
            settings.intelligence_base_url,
            AUDIENCE,
            ServiceTokenSigner.from_settings(),
            timeout=settings.http_timeout_seconds,
        )
