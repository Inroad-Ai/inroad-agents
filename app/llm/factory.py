"""A LangChain chat model from a ModelChoice, built per call so a user's key
lives only as long as the call. Building makes no network request."""

from __future__ import annotations

from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from app.core.settings import settings
from app.llm.registry import ModelChoice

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
    if choice.provider == "modelscope":
        kwargs["base_url"] = settings.modelscope_base_url
    return init_chat_model(choice.model, **kwargs)
