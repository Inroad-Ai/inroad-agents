"""One reading of provider errors for every provider: LangChain's model
errors (Gemini) and HTTP status errors (OpenAI, Groq, ModelScope)."""

from __future__ import annotations

import httpx2
import pytest
from langchain_core.exceptions import (
    ModelAuthenticationError,
    ModelInvalidRequestError,
    ModelRateLimitError,
)
from openai import APIError

from app.conversations.service import error_code_for
from app.llm.errors import key_rejected, rate_limited, request_refused


class _StatusError(Exception):
    def __init__(self, status: int) -> None:
        self.status_code = status
        self.body: object = None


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


def test_a_request_the_model_cannot_take_is_told_apart():
    assert request_refused(_StatusError(400)) and request_refused(ModelInvalidRequestError("x"))
    assert not request_refused(_StatusError(429)) and not request_refused(ValueError())


def test_a_limit_reported_in_the_middle_of_an_answer_is_still_a_limit() -> None:
    """OpenAI reports it inside the stream, where there is no HTTP status."""
    request = httpx2.Request("POST", "https://api.openai.com/v1/responses")
    for body in (
        {"code": "credit_balance_exhausted", "type": "insufficient_quota"},
        {"code": "rate_limit_exceeded", "type": "tokens"},
    ):
        assert rate_limited(APIError("no", request, body=body))
    assert not rate_limited(APIError("no", request, body={"code": "server_error"}))


def test_a_wrong_grok_key_is_a_rejected_key_although_xai_answers_400():
    wrong_key = _StatusError(400)
    wrong_key.body = "Incorrect API key provided. You can obtain an API key from xAI."
    assert key_rejected(wrong_key)
    assert not key_rejected(_StatusError(400))
