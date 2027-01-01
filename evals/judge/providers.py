"""What a judge's provider says back, in words of our own: its models, and why a call
failed. The provider's own text is never passed on, since it can repeat part of a key."""

from __future__ import annotations

import re
from typing import Any

import httpx
from langchain_core.exceptions import (
    ModelConnectionError,
    ModelNotFoundError,
    ModelPermissionDeniedError,
    ModelTimeoutError,
)

from app.llm.errors import key_rejected, rate_limited, request_refused

NO_CREDIT = {"insufficient_quota", "credit_balance_exhausted"}
# Trying the next turn cannot help: the same key and model will fail the same way.
HOPELESS = {
    "key_rejected",
    "key_not_allowed",
    "key_leaked",
    "key_restricted",
    "project_denied",
    "api_disabled",
    "no_credit",
    "model_not_found",
}
LIST_TIMEOUT_SECONDS = 20
_ADDRESS = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
}
# Models that are not for reading a text and answering in a fixed shape.
_NOT_CHAT = re.compile(
    r"embed|whisper|tts|dall-e|image|audio|realtime|moderation|transcri|speech|sora|veo"
    r"|imagen|live|babbage|davinci|aqa|banana|lyria|omni|robotics|computer-use|deep-research"
    r"|antigravity",
    re.IGNORECASE,
)


# What a provider says when it knows the key but will not serve it (403).
_DENIED = (
    ("leaked", "key_leaked"),
    ("denied access", "project_denied"),
    ("service_disabled", "api_disabled"),
    ("has not been used in project", "api_disabled"),
    ("are blocked", "key_restricted"),
    ("_blocked", "key_restricted"),
)


def denied(text: str) -> str:
    """Why a real key was refused, as a code: the text itself may name the account."""
    said = text.lower()
    return next((code for words, code in _DENIED if words in said), "key_not_allowed")


def why(exc: BaseException) -> str:
    """One code for the admin console, which explains it."""
    # Claude reports an empty balance, and Gemini a bad key, as a plain refused request.
    said = str(exc).lower()
    if getattr(exc, "code", None) in NO_CREDIT or "credit balance" in said:
        return "no_credit"
    # 403: the key is real, but its project may not use this model.
    if isinstance(exc, ModelPermissionDeniedError) or getattr(exc, "status_code", None) == 403:
        return denied(said)
    if key_rejected(exc) or "api key not valid" in said:
        return "key_rejected"
    if isinstance(exc, ModelNotFoundError) or getattr(exc, "status_code", None) == 404:
        return "model_not_found"
    if rate_limited(exc):
        return "rate_limited"
    if isinstance(exc, ModelConnectionError | ModelTimeoutError | OSError | httpx.HTTPError):
        return "provider_unavailable"
    return "request_refused" if request_refused(exc) else "provider_unavailable"


class ModelsNotListed(Exception):
    """`reason` is a code from `why` or `denied`, or models_unavailable."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


async def list_models(
    provider: str, key: str, base_url: str = "", transport: httpx.AsyncBaseTransport | None = None
) -> list[str]:
    """The chat models this key can use. Gemini lists them even for a key it will not
    serve, so there one tiny request is made too."""
    headers = {"Authorization": f"Bearer {key}"}
    params: dict[str, Any] = {}
    if provider == "anthropic":
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
        params = {"limit": 1000}
    elif provider == "gemini":
        headers = {"x-goog-api-key": key}
        params = {"pageSize": 1000}
    url = f"{(base_url or _ADDRESS[provider]).rstrip('/')}/models"
    try:
        async with httpx.AsyncClient(timeout=LIST_TIMEOUT_SECONDS, transport=transport) as client:
            response = await client.get(url, headers=headers, params=params)
    except (httpx.HTTPError, ValueError) as exc:  # ValueError: a key no header can hold
        reason = "models_unavailable" if isinstance(exc, httpx.HTTPError) else "key_rejected"
        raise ModelsNotListed(reason) from None
    if response.status_code in (401, 403) or "api key not valid" in response.text[:2000].lower():
        raise ModelsNotListed("key_rejected")
    if "credit balance" in response.text[:2000].lower() and response.status_code >= 400:
        raise ModelsNotListed("no_credit")
    try:
        body = response.raise_for_status().json()
        found = body["models"] if provider == "gemini" else body["data"]
        names = [
            str(m["name"]).removeprefix("models/") if provider == "gemini" else str(m["id"])
            for m in found
            if provider != "gemini"
            or "generateContent" in (m.get("supportedGenerationMethods") or [])
        ]
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
        raise ModelsNotListed("models_unavailable") from None
    models = sorted({n for n in names if not _NOT_CHAT.search(n)})
    if provider == "gemini" and models:
        await _try_gemini(f"{url}/{_cheapest(models)}:generateContent", headers, transport)
    return models


def _cheapest(models: list[str]) -> str:
    return next((m for kind in ("flash-lite", "flash") for m in models if kind in m), models[0])


async def _try_gemini(
    url: str, headers: dict[str, str], transport: httpx.AsyncBaseTransport | None
) -> None:
    """Raises only when Gemini refuses the key itself: a busy model or a used-up
    limit says nothing about the other models."""
    body = {
        "contents": [{"role": "user", "parts": [{"text": "Hi"}]}],
        "generationConfig": {"maxOutputTokens": 1},
    }
    try:
        async with httpx.AsyncClient(timeout=LIST_TIMEOUT_SECONDS, transport=transport) as client:
            response = await client.post(url, headers=headers, json=body)
    except httpx.HTTPError:
        return
    if response.status_code == 403:
        raise ModelsNotListed(denied(response.text))
    if response.status_code == 401:
        raise ModelsNotListed("key_rejected")
