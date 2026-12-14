"""One reading of provider errors for every provider: LangChain's model
errors (Gemini) and HTTP status errors (OpenAI, Groq, ModelScope)."""

from __future__ import annotations

import pytest
from langchain_core.exceptions import ModelAuthenticationError, ModelRateLimitError

from app.conversations.service import error_code_for
from app.llm.errors import key_rejected, rate_limited


class _StatusError(Exception):
    def __init__(self, status: int) -> None:
        self.status_code = status


@pytest.mark.parametrize("exc", [ModelRateLimitError("quota"), _StatusError(429)])
def test_rate_limits_are_read_the_same_for_every_provider(exc):
    assert rate_limited(exc) and not key_rejected(exc)
    assert error_code_for(exc) == "llm_rate_limited"


@pytest.mark.parametrize(
    "exc", [ModelAuthenticationError("bad key"), _StatusError(401), _StatusError(403)]
)
def test_rejected_keys_are_read_the_same_for_every_provider(exc):
    assert key_rejected(exc) and not rate_limited(exc)


def test_other_errors_are_neither():
    assert not rate_limited(ValueError()) and not key_rejected(_StatusError(500))
    assert error_code_for(ValueError()) == "turn_failed"
