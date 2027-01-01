"""The model onboarding intake uses: the platform's own Gemini key for this
feature only. It never resolves a user's key, because the person has not had a
chance to add one yet."""

from __future__ import annotations

from app.core.settings import settings
from app.llm.registry import LLMNotConfigured, ModelChoice
from app.observability.callback import blocked_call


def intake_choice() -> ModelChoice:
    key = settings.intake_gemini_api_key
    if not key.get_secret_value():
        blocked_call("not_configured", provider="gemini")
        raise LLMNotConfigured("No intake key")
    return ModelChoice(
        provider="gemini", model=settings.intake_gemini_model, api_key=key, source="platform"
    )
