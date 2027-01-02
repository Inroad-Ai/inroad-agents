"""Shared fixtures. DATABASE_URL has to be set (see .env.example) because
app.core.database builds a SQLAlchemy engine at import time."""

from __future__ import annotations

import asyncio
import ipaddress
import os
import socket
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import get_args

import asyncpg
import pytest
import pytest_asyncio
from alembic.config import Config
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from alembic import command
from app.core.database import get_db
from app.core.security.service_auth import get_service_auth
from app.core.security.service_auth_keys import build_binding
from app.core.settings import LLMProvider, settings
from app.main import app
from app.observability.config import config
from tests.support.service_tokens import API, bearer, trusted

_LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1", None})
TEST_DB_NAME = os.environ.get("AGENTS_TEST_DB_NAME", "inroad_agents_test")
_ALEMBIC_INI = Path(__file__).resolve().parents[1] / "alembic.ini"


@pytest.fixture(autouse=True)
def _no_keys(monkeypatch):
    """Whatever the developer's .env holds: no signing key, no provider key,
    nobody trusted. A test that needs one sets it itself."""
    monkeypatch.setattr(settings, "service_token_key_id", "")
    monkeypatch.setattr(settings, "service_token_private_key", SecretStr(""))
    monkeypatch.setattr(settings, "service_auth_trusted_issuers", "")
    for provider in get_args(LLMProvider):
        monkeypatch.setattr(settings, f"{provider}_api_key", SecretStr(""))
    # Nor the developer's model choices: the platform default is OpenAI, no per-role override.
    monkeypatch.setattr(settings, "platform_llm_provider", "openai")
    monkeypatch.setattr(settings, "platform_llm_model", "gpt-6-luna")
    for role in ("concierge", "planner", "writer", "reader"):
        monkeypatch.setattr(settings, f"platform_model_{role}", "")


@pytest.fixture(autouse=True)
def _no_observability_writes(monkeypatch):
    """Nothing is sent to LangSmith, whatever the developer's .env holds, unless a test
    turns it on with a stand-in."""
    monkeypatch.setattr(config, "langsmith_enabled", False)


def _is_ip_literal(name: str) -> bool:
    try:
        ipaddress.ip_address(name.strip("[]"))
    except ValueError:
        return False
    return True


@pytest.fixture(autouse=True)
def _no_outbound_network(monkeypatch):
    """No test resolves or connects to a public host: a forgotten mock fails
    here. Loopback stays reachable for the test Postgres and Redis."""
    real = socket.getaddrinfo

    def guarded(host, *args, **kwargs):
        name = host.decode() if isinstance(host, bytes) else host
        if name not in _LOOPBACK and not _is_ip_literal(name):
            raise OSError(f"tests may not resolve {name!r}: mock the provider")
        return real(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", guarded)

    def _check_address(address):
        if isinstance(address, tuple) and address:
            ip = ipaddress.ip_address(str(address[0]).split("%")[0])
            if not ip.is_loopback:
                raise OSError(f"tests may not connect to {address[0]!r}: mock the provider")

    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def guarded_connect(self, address):
        _check_address(address)
        return real_connect(self, address)

    def guarded_connect_ex(self, address):
        _check_address(address)
        return real_connect_ex(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)


def with_database(url: str, dbname: str) -> str:
    base, _, _ = url.rpartition("/")
    return f"{base}/{dbname}"


def plain_dsn(url: str) -> str:
    """asyncpg and psycopg want postgresql://, not SQLAlchemy's +asyncpg."""
    return url.replace("postgresql+asyncpg://", "postgresql://")


async def _ensure_test_database() -> None:
    conn = await asyncpg.connect(plain_dsn(with_database(settings.database_url, "postgres")))
    try:
        exists = await conn.fetchval("SELECT 1 FROM pg_database WHERE datname = $1", TEST_DB_NAME)
        if not exists:
            await conn.execute(f'CREATE DATABASE "{TEST_DB_NAME}"')
    finally:
        await conn.close()


def migrate(url: str, revision: str = "head") -> None:
    config = Config(str(_ALEMBIC_INI))
    config.attributes["configure_url"] = url
    command.upgrade(config, revision)


@pytest.fixture(scope="session")
def test_database_url() -> str:
    """Created and migrated once per session. Hands out only the URL: each
    test builds its own engine on its own event loop."""
    asyncio.run(_ensure_test_database())
    url = with_database(settings.database_url, TEST_DB_NAME)
    migrate(url)
    return url


@pytest_asyncio.fixture
async def db_session(test_database_url: str) -> AsyncGenerator[AsyncSession, None]:
    """One real transaction per test, rolled back after."""
    engine = create_async_engine(test_database_url)
    try:
        async with engine.connect() as connection:
            await connection.begin()
            session = AsyncSession(
                bind=connection,
                expire_on_commit=False,
                join_transaction_mode="create_savepoint",
            )
            try:
                yield session
            finally:
                await session.close()
                await connection.rollback()
    finally:
        await engine.dispose()


@pytest_asyncio.fixture
async def api_client(db_session, monkeypatch) -> AsyncGenerator[AsyncClient, None]:  # type: ignore[no-untyped-def]
    """The app over ASGI, trusting a test inroad-api key, with every scope's
    token by default."""
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_service_auth] = lambda: build_binding(trusted(API.entry()))
    monkeypatch.setattr(settings, "agents_callers", ["inroad-api"])
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test", headers=bearer()
        ) as client:
            yield client
    finally:
        app.dependency_overrides.clear()
