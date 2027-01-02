"""The judge model: any of the providers below, chosen in .env, on the command line or in
the admin console.

It is kept apart from app/llm on purpose. The judge must be free to differ from the
model it scores, and its calls are not part of any person's record."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.settings import settings
from app.llm.errors import rate_limited
from evals.judge.providers import NO_CREDIT
from evals.judge.rubric import Verdict

_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
TIMEOUT_SECONDS = 180
MAX_RETRIES = 2
RATE_LIMIT_WAITS = (15, 30, 60)  # seconds
ATTEMPTS = 2


@dataclass(frozen=True)
class Provider:
    langchain: str
    # How this provider returns an answer in a fixed shape.
    method: str
    platform_key: str | None = None


PROVIDERS = {
    "openai": Provider("openai", "json_schema", "openai_api_key"),
    "anthropic": Provider("anthropic", "json_schema"),
    "gemini": Provider("google_genai", "json_schema", "gemini_api_key"),
    # Qwen speaks the OpenAI API: on ModelScope by default, elsewhere with JUDGE_BASE_URL.
    "qwen": Provider("openai", "function_calling", "modelscope_api_key"),
}


class JudgeConfig(BaseSettings):
    model_config = SettingsConfigDict(env_file=_ENV_FILE, extra="ignore", hide_input_in_errors=True)

    judge_provider: str = ""
    judge_model: str = ""
    judge_api_key: SecretStr = SecretStr("")
    judge_base_url: str = ""


class JudgeNotReady(Exception):
    """The judge model is not set up; the text says what to do."""


class NoJudgeKey(JudgeNotReady):
    """No key was given and none is saved for this provider."""


class NoVerdict(Exception):
    """The judge answered, but not with a usable verdict."""


@dataclass(frozen=True)
class JudgeModel:
    provider: str
    name: str
    api_key: SecretStr
    base_url: str


def choose(
    config: JudgeConfig, provider: str | None, name: str | None, given: SecretStr | None = None
) -> JudgeModel:
    """What was asked for wins over .env, and a key `given` for this run over a saved one.
    Nothing is picked for you."""
    chosen = (provider or config.judge_provider).strip().lower()
    model = (name or config.judge_model).strip()
    if chosen not in PROVIDERS or not model:
        raise JudgeNotReady(
            "choose the judge model: --provider and --model, or JUDGE_PROVIDER and JUDGE_MODEL "
            f"in .env (providers: {', '.join(PROVIDERS)})"
        )
    key = SecretStr("")
    # The judge's key and address belong to the provider named in .env, no other.
    own = chosen == config.judge_provider.strip().lower()
    if own:
        key = config.judge_api_key
    fallback = PROVIDERS[chosen].platform_key
    base_url = config.judge_base_url if own else ""
    if not key.get_secret_value() and fallback and not base_url:
        key = getattr(settings, fallback)
    key = given or key
    if not key.get_secret_value():
        raise NoJudgeKey(
            f"no API key for {chosen}: set JUDGE_PROVIDER={chosen} and JUDGE_API_KEY in .env"
        )
    if chosen == "qwen" and not base_url:
        base_url = settings.modelscope_base_url
    return JudgeModel(chosen, model, key, base_url)


def build(judge: JudgeModel) -> Any:
    """A model that answers with a Verdict. Makes no network request."""
    provider = PROVIDERS[judge.provider]
    kwargs: dict[str, Any] = {
        "model_provider": provider.langchain,
        "api_key": judge.api_key.get_secret_value(),
        "timeout": TIMEOUT_SECONDS,
        "max_retries": MAX_RETRIES,
    }
    if judge.base_url:
        kwargs["base_url"] = judge.base_url
    if judge.provider == "anthropic":
        # Room for the model's own thinking, which counts towards this limit.
        kwargs["max_tokens"] = 16_000
    model = init_chat_model(judge.name, **kwargs)
    return model.with_structured_output(Verdict, method=provider.method, include_raw=True)


async def _patiently(model: Any, messages: list[Any]) -> Any:
    """A rate limit passes within a minute or two, so it is waited out: skipping turns would
    leave the score to the ones that happened to fit."""
    for wait in RATE_LIMIT_WAITS:
        try:
            return await model.ainvoke(messages)
        except Exception as exc:
            # Waiting does not help an account with no credit.
            if not rate_limited(exc) or getattr(exc, "code", None) in NO_CREDIT:
                raise
        await asyncio.sleep(wait)
    return await model.ainvoke(messages)


async def ask(model: Any, system: str, turn: str) -> tuple[Verdict, dict[str, int]]:
    """One verdict and the tokens it used. A reply in the wrong shape is asked for once
    more; an error from the provider is raised as it is."""
    used = {"input_tokens": 0, "output_tokens": 0}
    for _ in range(ATTEMPTS):
        reply = await _patiently(model, [SystemMessage(system), HumanMessage(turn)])
        usage = getattr(reply["raw"], "usage_metadata", None) or {}
        for name in used:
            used[name] += usage.get(name) or 0
        if isinstance(reply["parsed"], Verdict):
            return reply["parsed"], used
    raise NoVerdict("the judge did not answer in the asked shape")
