"""pydantic-settings config. Nothing else reads os.environ directly."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.security.service_auth_keys import parse_trusted_issuers

_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"

# "xai" is Grok, made by xAI. "groq" is Groq, a different company that hosts open models.
# Also the order they stand in for each other. Groq and ModelScope come last: Groq's free
# plan takes 8,000 tokens a minute, and one Ask IntroLee question is about 10,000.
LLMProvider = Literal["openai", "gemini", "xai", "claude", "groq", "modelscope"]

# The only OpenAI models agents run, on the platform key or a user's own.
# gpt-4o and gpt-4.1 shut down in the API on 14 January 2027.
OPENAI_MODELS = frozenset({"gpt-6-luna"})


class Settings(BaseSettings):
    # hide_input_in_errors: a validation error must never echo a secret.
    model_config = SettingsConfigDict(env_file=_ENV_FILE, extra="ignore", hide_input_in_errors=True)

    # development | staging | production
    env: str = "development"
    log_level: str = "INFO"

    database_url: str = ""
    redis_url: str = "redis://localhost:6379"
    # Its own arq queue, so another service's worker on the same Redis never takes an agents job.
    arq_queue_name: str = "arq:agents"

    # A-03: who may call this service. Public keys only; empty means every
    # authenticated route answers 503.
    service_auth_trusted_issuers: str = ""
    agents_callers: list[str] = Field(default_factory=list)

    # A-03: this service's own identity, for calling inroad-api, sourcing and intelligence.
    service_token_issuer: str = "inroad-agents"
    service_token_key_id: str = ""
    service_token_private_key: SecretStr = SecretStr("")
    service_token_lifetime_seconds: int = Field(default=120, ge=60, le=900)

    inroad_api_base_url: str = ""
    sourcing_base_url: str = ""
    intelligence_base_url: str = ""
    http_timeout_seconds: float = Field(default=15.0, gt=0, le=60)

    # Platform models, used when a user has not assigned their own key to a role.
    platform_llm_provider: LLMProvider = "openai"
    # Empty uses the provider's own model below, so switching provider is one setting.
    # With the openai provider, this and the per-role models must be in OPENAI_MODELS.
    platform_llm_model: str = ""
    # Optional per-role platform models (same provider); empty uses platform_llm_model.
    platform_model_concierge: str = ""
    platform_model_planner: str = ""
    platform_model_writer: str = ""
    platform_model_reader: str = ""
    # When the provider above fails (no credits, limit, outage), try the others that have
    # a key. Never used for a call on a user's own key.
    platform_llm_fallback: bool = True
    openai_api_key: SecretStr = SecretStr("")
    gemini_api_key: SecretStr = SecretStr("")
    groq_api_key: SecretStr = SecretStr("")
    modelscope_api_key: SecretStr = SecretStr("")
    modelscope_base_url: str = "https://api-inference.modelscope.ai/v1"
    xai_api_key: SecretStr = SecretStr("")
    xai_base_url: str = "https://api.x.ai/v1"
    claude_api_key: SecretStr = SecretStr("")
    # The model each provider runs when it is a fallback, or when no model is named above.
    openai_model: str = "gpt-6-luna"
    gemini_model: str = "gemini-3.5-flash-lite"
    groq_model: str = "openai/gpt-oss-20b"
    modelscope_model: str = "Qwen/Qwen3-235B-A22B-Instruct-2507"
    xai_model: str = "grok-4.20-non-reasoning"
    claude_model: str = "claude-haiku-5-5"
    llm_timeout_seconds: float = Field(default=60.0, gt=0, le=600)
    # Onboarding intake runs on its own Gemini key and model, never a user's key, so its
    # spend and quota are separate. Empty key: intake answers "fallback" and the web asks
    # the two fixed questions.
    intake_gemini_api_key: SecretStr = SecretStr("")
    intake_gemini_model: str = "gemini-3.5-flash-lite"
    # Research sessions use paid web search; the run budget (app/executor/budget.py) bounds them.
    research_sessions_enabled: bool = True

    @model_validator(mode="after")
    def _openai_models_are_supported(self) -> Settings:
        models = [self.openai_model]
        if self.platform_llm_provider == "openai":
            models += [self.platform_llm_model] + [
                getattr(self, f"platform_model_{role}")
                for role in ("concierge", "planner", "writer", "reader")
            ]
        if any(model and model not in OPENAI_MODELS for model in models):
            raise ValueError(f"OpenAI platform models must be one of {sorted(OPENAI_MODELS)}")
        return self

    @model_validator(mode="after")
    def _service_auth_keys_parse(self) -> Settings:
        # Raises ServiceAuthSettingsError (not ValueError) so pydantic cannot
        # wrap it with the input attached.
        parse_trusted_issuers(self.service_auth_trusted_issuers)
        return self

    @model_validator(mode="after")
    def _require_own_queue(self) -> Settings:
        if self.arq_queue_name in ("", "arq:queue"):
            raise ValueError("ARQ_QUEUE_NAME must be set, and not to arq's shared default")
        return self

    @model_validator(mode="after")
    def _require_database_url_outside_development(self) -> Settings:
        if self.env != "development" and not self.database_url:
            raise ValueError("DATABASE_URL is required when ENV is not 'development'")
        return self


settings = Settings()
