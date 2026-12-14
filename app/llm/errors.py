"""Provider errors read one way for every provider: LangChain's typed model
errors (what Gemini raises) or an HTTP status on the error or its response
(OpenAI, Groq and OpenAI-compatible providers)."""

from __future__ import annotations

from langchain_core.exceptions import (
    ModelAuthenticationError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
)


def _status(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None) or getattr(
        getattr(exc, "response", None), "status_code", None
    )
    return status if isinstance(status, int) else None


def rate_limited(exc: BaseException) -> bool:
    return isinstance(exc, ModelRateLimitError) or _status(exc) == 429


def key_rejected(exc: BaseException) -> bool:
    return isinstance(exc, ModelAuthenticationError | ModelPermissionDeniedError) or _status(
        exc
    ) in (401, 403)
