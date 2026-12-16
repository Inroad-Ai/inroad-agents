from __future__ import annotations

import pytest

from app.core.settings import Settings


def test_shared_arq_queue_is_refused():
    with pytest.raises(ValueError):
        Settings(_env_file=None, arq_queue_name="arq:queue")


def test_empty_arq_queue_is_refused():
    with pytest.raises(ValueError):
        Settings(_env_file=None, arq_queue_name="")


def test_defaults():
    defaults = Settings(_env_file=None)
    assert defaults.arq_queue_name == "arq:agents"
    assert defaults.service_token_issuer == "inroad-agents"
    assert defaults.agents_callers == []
    assert defaults.platform_llm_provider == "openai"


def test_database_url_required_outside_development():
    with pytest.raises(ValueError):
        Settings(_env_file=None, env="production", database_url="")
