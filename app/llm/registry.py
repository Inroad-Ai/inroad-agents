"""Which model and key an agent role uses for one user: the user's own
assignment when they made one (bring your own key), else the platform default."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Literal, Protocol

from pydantic import SecretStr

from app.core.settings import LLMProvider, settings
from app.llm.roles import AgentRole


class LLMNotConfigured(RuntimeError):
    """No usable key for the platform default. Carries no key material."""


@dataclass(frozen=True)
class ModelChoice:
    provider: LLMProvider
    model: str
    api_key: SecretStr = field(repr=False)
    source: Literal["platform", "user"]

    def __str__(self) -> str:
        return f"{self.provider}:{self.model} ({self.source})"


class KeyResolver(Protocol):
    async def user_choice(self, user_id: uuid.UUID, role: AgentRole) -> ModelChoice | None: ...


class NoUserKeys:
    """Until inroad-api is wired in: every role uses the platform default."""

    async def user_choice(self, user_id: uuid.UUID, role: AgentRole) -> ModelChoice | None:
        return None


_PLATFORM_KEYS = {
    "openai": "openai_api_key",
    "gemini": "gemini_api_key",
    "groq": "groq_api_key",
    "modelscope": "modelscope_api_key",
}


def platform_choice(role: AgentRole | None = None) -> ModelChoice:
    provider = settings.platform_llm_provider
    key: SecretStr = getattr(settings, _PLATFORM_KEYS[provider])
    if not key.get_secret_value():
        raise LLMNotConfigured(f"No platform key for {provider}")
    role_model = getattr(settings, f"platform_model_{role.name.lower()}", "") if role else ""
    return ModelChoice(
        provider=provider,
        model=role_model or settings.platform_llm_model,
        api_key=key,
        source="platform",
    )


async def resolve(user_id: uuid.UUID, role: AgentRole, resolver: KeyResolver) -> ModelChoice:
    return await resolver.user_choice(user_id, role) or platform_choice(role)
