"""Shared fixtures. DATABASE_URL has to be set (see .env.example) because
app.core.database builds a SQLAlchemy engine at import time."""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import AsyncGenerator

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr

from app.core.security.service_auth import get_service_auth
from app.core.security.service_auth_keys import build_binding
from app.core.settings import settings
from app.main import app
from tests.support.service_tokens import API, bearer, trusted

_LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1", None})


@pytest.fixture(autouse=True)
def _no_keys(monkeypatch):
    """Whatever the developer's .env holds: no signing key, no provider key,
    nobody trusted. A test that needs one sets it itself."""
    monkeypatch.setattr(settings, "service_token_key_id", "")
    monkeypatch.setattr(settings, "service_token_private_key", SecretStr(""))
    monkeypatch.setattr(settings, "service_auth_trusted_issuers", "")
    for name in ("openai_api_key", "gemini_api_key", "groq_api_key", "modelscope_api_key"):
        monkeypatch.setattr(settings, name, SecretStr(""))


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


@pytest_asyncio.fixture
async def api_client(monkeypatch) -> AsyncGenerator[AsyncClient, None]:  # type: ignore[no-untyped-def]
    """The app over ASGI, trusting a test inroad-api key, with every scope's
    token by default."""
    app.dependency_overrides[get_service_auth] = lambda: build_binding(trusted(API.entry()))
    monkeypatch.setattr(settings, "agents_callers", ["inroad-api"])
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test", headers=bearer()
        ) as client:
            yield client
    finally:
        app.dependency_overrides.clear()
