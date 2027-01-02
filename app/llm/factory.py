"""A LangChain chat model from a ModelChoice, built per call so a user's key
lives only as long as the call. Building makes no network request."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable
from importlib import import_module
from typing import Any, cast

import httpx
import httpx2
from langchain.chat_models import init_chat_model
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.exceptions import ModelError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessageChunk
from langchain_core.runnables import Runnable, RunnableConfig, RunnableWithFallbacks
from pydantic import BaseModel

from app.core.settings import OPENAI_MODELS, settings
from app.llm.errors import failure_fields
from app.llm.output import text_of
from app.llm.registry import LLMNotConfigured, ModelChoice
from app.observability.callback import ModelCallRecorder

logger = logging.getLogger(__name__)

_PROVIDERS = {
    "openai": "openai",
    "gemini": "google_genai",
    "groq": "groq",
    # ModelScope speaks the OpenAI Chat Completions API at its own base URL.
    "modelscope": "openai",
    # So does xAI, for Grok.
    "xai": "openai",
    "claude": "anthropic",
}

# The library whose APIError each provider's failed calls raise.
_SDKS = {
    "openai": "openai",
    "gemini": "google.genai.errors",
    "groq": "groq",
    "modelscope": "openai",
    "xai": "openai",
    "claude": "anthropic",
}

# Retries stay on the same key; a rejected user key is never retried on the platform key.
MAX_RETRIES = 2


class _LogFailure(BaseCallbackHandler):
    """Says which provider failed: with a fallback behind it, nobody sees an error."""

    def __init__(self, choice: ModelChoice) -> None:
        self._name = str(choice)

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        fields = {"model": self._name, **failure_fields(error)}
        logger.warning("llm.call_failed", extra={"extra_fields": fields})


def _says_something(chunk: Any) -> bool:
    return not isinstance(chunk, AIMessageChunk) or bool(text_of(chunk) or chunk.tool_call_chunks)


class _Chain(RunnableWithFallbacks[Any, Any]):
    """LangChain moves on only when a stream fails before its first chunk. OpenAI opens the
    stream with an empty chunk and then says the account has no credits, so here a provider
    counts as answering once it has sent words or a tool call."""

    async def astream(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> AsyncIterator[Any]:
        first_error: BaseException | None = None
        for runnable in self.runnables:
            held: list[Any] = []
            answering = False
            try:
                async for chunk in runnable.astream(input, config, **kwargs):
                    held.append(chunk)
                    answering = answering or _says_something(chunk)
                    if answering:
                        for ready in held:
                            yield ready
                        held = []
            except self.exceptions_to_handle as exc:
                # Part of the answer is already on the person's screen: never start another.
                if answering:
                    raise
                first_error = first_error or exc
                continue
            for ready in held:
                yield ready
            return
        if first_error:
            raise first_error


def _with_fallbacks(choice: ModelChoice, build: Callable[[ModelChoice, int], Any]) -> Any:
    """What `build` makes for the choice, handing a failed call to the next provider. Only a
    provider's own failure moves on: an answer that does not fit its schema is not one."""
    chain = (choice, *choice.fallbacks)
    # A provider with another behind it hands over at once instead of retrying.
    first, *rest = [
        build(c, MAX_RETRIES if place == len(chain) else 0) for place, c in enumerate(chain, 1)
    ]
    if not rest:
        return first
    failures = {import_module(_SDKS[c.provider]).APIError for c in chain}
    return _Chain(
        runnable=first,
        fallbacks=rest,
        # Gemini's library can drop a connection under either name of httpx.
        exceptions_to_handle=(
            ModelError,
            httpx.HTTPError,
            httpx2.HTTPError,
            TimeoutError,
            *failures,
        ),
    )


def build_chat_model(choice: ModelChoice) -> BaseChatModel:
    # With fallbacks this is a wrapper that passes bind_tools and the calls through.
    return cast(BaseChatModel, _with_fallbacks(choice, _chat_model))


def _recorder(choice: ModelChoice) -> ModelCallRecorder:
    """Saves each call of this one provider (app/observability). Read only."""
    return ModelCallRecorder(choice.provider, choice.model, choice.source, choice.role)


def _chat_model(
    choice: ModelChoice, max_retries: int, recorder: ModelCallRecorder | None = None
) -> BaseChatModel:
    kwargs: dict[str, Any] = {
        "model_provider": _PROVIDERS[choice.provider],
        "api_key": choice.api_key.get_secret_value(),
        "timeout": settings.llm_timeout_seconds,
        "max_retries": max_retries,
        "callbacks": [_LogFailure(choice), recorder or _recorder(choice)],
    }
    if choice.provider == "openai":
        if choice.model not in OPENAI_MODELS:
            raise LLMNotConfigured(f"OpenAI model {choice.model!r} is not supported")
        # Reasoning is on by default; tool calls in Chat Completions need it off.
        kwargs["reasoning_effort"] = "none"
    if choice.provider == "modelscope":
        kwargs["base_url"] = settings.modelscope_base_url
    if choice.provider == "xai":
        kwargs["base_url"] = settings.xai_base_url
    if choice.provider == "claude":
        # On by default, and a saved thought is refused once the system prompt has changed,
        # which Ask Introlee's does between turns.
        kwargs["thinking"] = {"type": "disabled"}
    return init_chat_model(choice.model, **kwargs)


# How each provider returns a schema'd answer reliably. Gemini's function calls
# send nested objects as JSON text; OpenAI's strict JSON schema refuses
# free-form objects (our mission briefs), so its function calling is used.
_STRUCTURED = {"gemini": "json_schema"}


def structured_method(provider: str) -> str:
    return _STRUCTURED.get(provider, "function_calling")


def structured(choice: ModelChoice, schema: type[BaseModel]) -> Runnable[Any, Any]:
    """A model that answers with `schema`, the right way for its provider."""

    def build(each: ModelChoice, max_retries: int) -> Runnable[Any, Any]:
        # The same recorder on the chain lets it save a reply that fails the schema as
        # invalid_output; it is one handler, so each call is still saved once.
        recorder = _recorder(each)
        return (
            _chat_model(each, max_retries, recorder)
            .with_structured_output(schema, method=structured_method(each.provider))
            .with_config(callbacks=[recorder])
        )

    return cast(Runnable[Any, Any], _with_fallbacks(choice, build))
