"""Which model an agent role uses for a user: their own key if they assigned
one, else the platform default. Keys never show up in a repr, str or error."""

from __future__ import annotations

import uuid

import pytest
from pydantic import SecretStr

from app.core.settings import settings
from app.llm.registry import LLMNotConfigured, ModelChoice, NoUserKeys, resolve
from app.llm.roles import AgentRole

SECRET = "sk-SECRET123"


class _UserHasKey:
    async def user_choice(self, user_id: uuid.UUID, role: AgentRole) -> ModelChoice | None:
        return ModelChoice(
            provider="gemini", model="gemini-x", api_key=SecretStr("user-key"), source="user"
        )


async def test_platform_default_comes_from_settings(monkeypatch):
    monkeypatch.setattr(settings, "platform_llm_provider", "openai")
    monkeypatch.setattr(settings, "platform_llm_model", "gpt-4o-mini")
    monkeypatch.setattr(settings, "platform_model_concierge", "")
    monkeypatch.setattr(settings, "openai_api_key", SecretStr(SECRET))
    choice = await resolve(uuid.uuid4(), AgentRole.CONCIERGE, NoUserKeys())
    assert (choice.provider, choice.model, choice.source) == ("openai", "gpt-4o-mini", "platform")
    assert choice.api_key.get_secret_value() == SECRET


async def test_platform_provider_is_configurable(monkeypatch):
    monkeypatch.setattr(settings, "platform_llm_provider", "groq")
    monkeypatch.setattr(settings, "platform_llm_model", "llama-x")
    monkeypatch.setattr(settings, "groq_api_key", SecretStr("gk"))
    choice = await resolve(uuid.uuid4(), AgentRole.PLANNER, NoUserKeys())
    assert (choice.provider, choice.model) == ("groq", "llama-x")


async def test_user_choice_wins(monkeypatch):
    monkeypatch.setattr(settings, "openai_api_key", SecretStr(SECRET))
    choice = await resolve(uuid.uuid4(), AgentRole.WRITER, _UserHasKey())
    assert (choice.provider, choice.source) == ("gemini", "user")


async def test_missing_platform_key_raises_llm_not_configured():
    with pytest.raises(LLMNotConfigured):
        await resolve(uuid.uuid4(), AgentRole.READER, NoUserKeys())


async def test_key_never_in_repr_or_str_or_error(monkeypatch):
    choice = ModelChoice(provider="openai", model="m", api_key=SecretStr(SECRET), source="user")
    assert "SECRET123" not in repr(choice)
    assert "SECRET123" not in str(choice)
    monkeypatch.setattr(settings, "openai_api_key", SecretStr(""))
    with pytest.raises(LLMNotConfigured) as caught:
        await resolve(uuid.uuid4(), AgentRole.READER, NoUserKeys())
    assert "SECRET123" not in str(caught.value)


async def test_each_role_can_have_its_own_platform_model(monkeypatch):
    monkeypatch.setattr(settings, "platform_llm_provider", "gemini")
    monkeypatch.setattr(settings, "platform_llm_model", "gemini-3.5-flash")
    monkeypatch.setattr(settings, "platform_model_reader", "gemini-3.5-flash-lite")
    monkeypatch.setattr(settings, "gemini_api_key", SecretStr("gk"))
    reader = await resolve(uuid.uuid4(), AgentRole.READER, NoUserKeys())
    concierge = await resolve(uuid.uuid4(), AgentRole.CONCIERGE, NoUserKeys())
    assert (reader.model, concierge.model) == ("gemini-3.5-flash-lite", "gemini-3.5-flash")
