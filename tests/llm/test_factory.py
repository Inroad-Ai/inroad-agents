"""Building a chat model from a choice: the right LangChain provider, the
user's key, and no network call while building."""

from __future__ import annotations

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from pydantic import SecretStr, ValidationError

from app.core.settings import Settings, settings
from app.llm.factory import build_chat_model
from app.llm.registry import LLMNotConfigured, ModelChoice


def _choice(provider: str, model: str = "m") -> ModelChoice:
    return ModelChoice(provider=provider, model=model, api_key=SecretStr("k-1"), source="user")  # type: ignore[arg-type]


def test_openai_builds_chat_openai_with_key():
    model = build_chat_model(_choice("openai", "gpt-6-luna"))
    assert isinstance(model, ChatOpenAI)
    assert model.openai_api_key.get_secret_value() == "k-1"  # type: ignore[union-attr]


def test_openai_turns_reasoning_off():
    model = build_chat_model(_choice("openai", "gpt-6-luna"))
    assert model.reasoning_effort == "none"  # type: ignore[attr-defined]


@pytest.mark.parametrize("name", ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1"])
def test_openai_refuses_a_retired_model(name):
    with pytest.raises(LLMNotConfigured):
        build_chat_model(_choice("openai", name))


def test_settings_refuse_a_retired_openai_platform_model():
    with pytest.raises(ValidationError, match="OpenAI platform models"):
        Settings(_env_file=None, platform_llm_provider="openai", platform_model_reader="gpt-4o")


def test_modelscope_uses_openai_provider_with_base_url():
    model = build_chat_model(_choice("modelscope", "Qwen/Qwen3"))
    assert isinstance(model, ChatOpenAI)
    assert model.openai_api_base == settings.modelscope_base_url
    assert model.reasoning_effort is None  # type: ignore[attr-defined]


def test_gemini_maps_to_google_genai():
    assert isinstance(build_chat_model(_choice("gemini", "gemini-x")), ChatGoogleGenerativeAI)


def test_groq_maps_to_groq():
    assert isinstance(build_chat_model(_choice("groq", "llama-x")), ChatGroq)


def test_grok_uses_openai_provider_with_xai_base_url():
    model = build_chat_model(_choice("xai", "grok-x"))
    assert isinstance(model, ChatOpenAI)
    assert model.openai_api_base == settings.xai_base_url
    assert model.reasoning_effort is None


def test_claude_maps_to_anthropic_with_thinking_off():
    model = build_chat_model(_choice("claude", "claude-haiku-5-5"))
    assert isinstance(model, ChatAnthropic)
    assert model.thinking == {"type": "disabled"}
