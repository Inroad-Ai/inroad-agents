"""Which model and key an agent role uses for one user: the user's own
assignment when they made one (bring your own key), else the platform default."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, replace
from typing import Literal, Protocol, get_args

from pydantic import SecretStr

from app.core.settings import LLMProvider, settings
from app.llm.roles import AgentRole
from app.observability.callback import blocked_call


class LLMNotConfigured(RuntimeError):
    """No usable key for the platform default. Carries no key material."""


@dataclass(frozen=True)
class ModelChoice:
    provider: LLMProvider
    model: str
    api_key: SecretStr = field(repr=False)
    source: Literal["platform", "user"]
    # Tried in order when this one fails. Always empty for a user's own key.
    fallbacks: tuple[ModelChoice, ...] = ()
    # The agent role it was chosen for, saved with each call (app/observability).
    role: str | None = field(default=None, compare=False)

    def __str__(self) -> str:
        return f"{self.provider}:{self.model} ({self.source})"


class KeyResolver(Protocol):
    async def user_choice(self, user_id: uuid.UUID, role: AgentRole) -> ModelChoice | None: ...


class NoUserKeys:
    """Until inroad-api is wired in: every role uses the platform default."""

    async def user_choice(self, user_id: uuid.UUID, role: AgentRole) -> ModelChoice | None:
        return None


def _on_platform_key(provider: LLMProvider, model: str = "") -> ModelChoice | None:
    """The platform's choice on one provider, or None when it has no key."""
    key: SecretStr = getattr(settings, f"{provider}_api_key")
    if not key.get_secret_value():
        return None
    return ModelChoice(
        provider=provider,
        model=model or getattr(settings, f"{provider}_model"),
        api_key=key,
        source="platform",
    )


def platform_choice(role: AgentRole | None = None) -> ModelChoice:
    """The selected provider, with the others that have a key behind it. When the
    selected one has no key, the first of the others takes its place."""
    selected = settings.platform_llm_provider
    role_model = getattr(settings, f"platform_model_{role.name.lower()}", "") if role else ""
    choices = [_on_platform_key(selected, role_model or settings.platform_llm_model)]
    if settings.platform_llm_fallback:
        choices += [_on_platform_key(p) for p in get_args(LLMProvider) if p != selected]
    usable = [c for c in choices if c]
    if not usable:
        blocked_call("not_configured", role=role.value if role else None, provider=selected)
        raise LLMNotConfigured(f"No platform key for {selected}")
    choice = replace(usable[0], fallbacks=tuple(usable[1:]))
    return _for_role(choice, role) if role else choice


def _for_role(choice: ModelChoice, role: AgentRole) -> ModelChoice:
    """The choice marked with its role, and every fallback behind it too."""
    fallbacks = tuple(replace(c, role=role.value) for c in choice.fallbacks)
    return replace(choice, role=role.value, fallbacks=fallbacks)


async def resolve(user_id: uuid.UUID, role: AgentRole, resolver: KeyResolver) -> ModelChoice:
    return _for_role(await resolver.user_choice(user_id, role) or platform_choice(role), role)
