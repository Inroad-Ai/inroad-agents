"""Observability settings, kept with the feature. Read from the same .env as
app/core/settings.py."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class ObservabilityConfig(BaseSettings):
    model_config = SettingsConfigDict(env_file=_ENV_FILE, extra="ignore", hide_input_in_errors=True)

    # Only the admin deployment, which signs with its own key, may read
    # /v1/observability (full model input and output). It is kept out of
    # agents_callers so that key reaches no other route.
    observability_callers: list[str] = Field(default_factory=lambda: ["inroad-admin"])
    # The whole record (jobs, steps, tools, data calls, model calls, eval scores) is kept
    # in LangSmith and nowhere else. Off, or outside the listed environments, nothing is
    # recorded and the admin views answer 503.
    langsmith_enabled: bool = False
    langsmith_api_key: SecretStr = SecretStr("")
    langsmith_project: str = "inroad-agents"
    # Empty uses LangSmith's default API (US); set it for the EU region.
    langsmith_endpoint: str = ""
    langsmith_envs: list[str] = Field(default_factory=lambda: ["development", "staging"])
    # Read only to refuse them: LangChain's own tracing switches send every prompt and
    # answer as they are, with no secret hiding. LANGSMITH_ENABLED is the way in.
    langsmith_tracing: bool = False
    langchain_tracing_v2: bool = False

    @property
    def langsmith_evals_project(self) -> str:
        """Eval runs and their scores, apart from the agents' own work."""
        return f"{self.langsmith_project}-evals"

    @model_validator(mode="after")
    def _check_langsmith(self) -> ObservabilityConfig:
        if self.langsmith_tracing or self.langchain_tracing_v2:
            raise ValueError(
                "LANGSMITH_TRACING and LANGCHAIN_TRACING_V2 must stay off: they send prompts "
                "and answers to LangSmith with no secret hiding; use LANGSMITH_ENABLED"
            )
        if self.langsmith_enabled and not self.langsmith_api_key.get_secret_value():
            raise ValueError("LANGSMITH_ENABLED needs LANGSMITH_API_KEY")
        return self


config = ObservabilityConfig()
