"""Provider errors read one way for every provider: LangChain's typed model
errors (what Gemini raises) or an HTTP status on the error or its response
(OpenAI, Groq and OpenAI-compatible providers)."""

from __future__ import annotations

from langchain_core.exceptions import (
    ModelAuthenticationError,
    ModelInvalidRequestError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
)

from app.core.logging import exception_fields


def _status(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None) or getattr(
        getattr(exc, "response", None), "status_code", None
    )
    return status if isinstance(status, int) else None


# OpenAI also reports these inside a stream that began well, where there is no status.
_LIMIT_CODES = {"rate_limit_exceeded", "insufficient_quota", "credit_balance_exhausted"}


def rate_limited(exc: BaseException) -> bool:
    return (
        isinstance(exc, ModelRateLimitError)
        or _status(exc) == 429
        or getattr(exc, "code", None) in _LIMIT_CODES
    )


def key_rejected(exc: BaseException) -> bool:
    status = _status(exc)
    return (
        isinstance(exc, ModelAuthenticationError | ModelPermissionDeniedError)
        or status in (401, 403)
        # xAI answers a wrong key with 400, so only its words, kept in the body, tell.
        or (status == 400 and "incorrect api key" in str(getattr(exc, "body", "")).lower())
    )


def request_refused(exc: BaseException) -> bool:
    """The provider would not take what was sent, such as a picture for a text-only model."""
    return isinstance(exc, ModelInvalidRequestError) or _status(exc) in (400, 415, 422)


def failure_fields(exc: BaseException) -> dict[str, object]:
    """Log fields for a failed model call: the class and place, and whether it was a
    rate limit. Never the message, which can echo the prompt."""
    return {**exception_fields(exc), "rate_limited": rate_limited(exc)}
