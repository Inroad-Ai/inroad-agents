"""A LangChain chat model from a ModelChoice, built per call so a user's key
lives only as long as the call. Building makes no network request."""

from __future__ import annotations

from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from app.core.settings import OPENAI_MODELS, settings
from app.llm.registry import LLMNotConfigured, ModelChoice

_PROVIDERS = {
    "openai": "openai",
    "gemini": "google_genai",
    "groq": "groq",
    # ModelScope speaks the OpenAI Chat Completions API at its own base URL.
    "modelscope": "openai",
}

# Retries stay on the same key; a rejected user key is never retried on the platform key.
MAX_RETRIES = 2


def build_chat_model(choice: ModelChoice) -> BaseChatModel:
    kwargs: dict[str, Any] = {
        "model_provider": _PROVIDERS[choice.provider],
        "api_key": choice.api_key.get_secret_value(),
        "timeout": settings.llm_timeout_seconds,
        "max_retries": MAX_RETRIES,
    }
    if choice.provider == "openai":
        if choice.model not in OPENAI_MODELS:
            raise LLMNotConfigured(f"OpenAI model {choice.model!r} is not supported")
        # Reasoning is on by default; tool calls in Chat Completions need it off.
        kwargs["reasoning_effort"] = "none"
    if choice.provider == "modelscope":
        kwargs["base_url"] = settings.modelscope_base_url
    return init_chat_model(choice.model, **kwargs)


# How each provider returns a schema'd answer reliably. Gemini's function calls
# send nested objects as JSON text; OpenAI's strict JSON schema refuses
# free-form objects (our mission briefs), so its function calling is used.
_STRUCTURED = {"gemini": "json_schema"}


def structured_method(provider: str) -> str:
    return _STRUCTURED.get(provider, "function_calling")


def structured(choice: ModelChoice, schema: type[BaseModel]) -> Runnable[Any, Any]:
    """A model that answers with `schema`, the right way for its provider."""
    return build_chat_model(choice).with_structured_output(
        schema, method=structured_method(choice.provider)
    )
