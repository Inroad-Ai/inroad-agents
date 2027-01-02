from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from pydantic import SecretStr

from app.core.security.service_auth import get_service_auth
from app.core.security.service_auth_keys import build_binding
from app.core.settings import settings
from app.main import app
from app.observability import langsmith_write, repository
from app.observability.config import config
from app.observability.writer import writer
from evals import record
from tests.observability.fake_langsmith import FakeLangSmith
from tests.support.service_tokens import API, Issuer, bearer, trusted

ADMIN = Issuer("inroad-admin", "k-admin")
READ = bearer("observability:read", ADMIN)


@pytest.fixture
def langsmith(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeLangSmith]:
    """LangSmith switched on, with the in-memory one in its place."""
    fake: Any = FakeLangSmith()
    monkeypatch.setattr(config, "langsmith_enabled", True)
    monkeypatch.setattr(config, "langsmith_api_key", SecretStr("ls-test-key"))
    monkeypatch.setattr(config, "langsmith_project", "agents-test")
    monkeypatch.setattr(config, "langsmith_envs", ["development", "staging"])
    monkeypatch.setattr(settings, "env", "development")
    monkeypatch.setattr(writer, "_get_client", lambda: fake)
    monkeypatch.setattr(repository, "client", lambda: fake)
    monkeypatch.setattr(record, "target", lambda: record.Target(fake, "agents-test-evals"))
    repository._project_ids.clear()
    langsmith_write.client.cache_clear()
    langsmith_write._warn_off_here.cache_clear()
    yield fake
    repository._project_ids.clear()
    langsmith_write.client.cache_clear()


@pytest.fixture
def api_client(api_client: Any) -> Any:
    """The shared client, also trusting the admin deployment's own key."""
    app.dependency_overrides[get_service_auth] = lambda: build_binding(
        trusted(API.entry(), ADMIN.entry())
    )
    return api_client
