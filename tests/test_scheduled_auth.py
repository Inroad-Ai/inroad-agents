"""Signed cron metadata reads retain the existing caller and scope boundary."""

from importlib import import_module

import pytest
from httpx import ASGITransport, AsyncClient
from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError

from app.core.database import get_db
from app.core.security.service_auth import get_service_auth
from app.core.security.service_auth_keys import build_binding
from app.core.settings import settings
from app.main import app
from tests.support.service_tokens import Issuer, trusted

pytestmark = pytest.mark.asyncio


async def test_schedule_route_auth_and_safe_unavailable_response(db_session, monkeypatch):
    admin, public = Issuer("inroad-admin", "k-admin"), Issuer("inroad-api", "k-api")
    app.dependency_overrides[get_service_auth] = lambda: build_binding(
        trusted(admin.entry(), public.entry())
    )
    app.dependency_overrides[get_db] = lambda: db_session
    redis = Redis.from_url(settings.redis_url)
    route = import_module("app.jobs.admin")
    from app.observability.config import config

    monkeypatch.setattr(config, "observability_callers", ["inroad-admin"])
    monkeypatch.setattr(app.state, "arq", redis, raising=False)

    def headers(issuer, scope):
        return {"Authorization": "Bearer " + issuer.token(scope)}

    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            path = "/admin/v1/scheduled-jobs"
            assert (await client.get(path)).status_code == 401
            assert (
                await client.get(path, headers=headers(admin, "not:allowed"))
            ).status_code == 403
            assert (
                await client.get(path, headers=headers(public, "observability:read"))
            ).status_code == 403
            response = await client.get(path, headers=headers(admin, "observability:read"))
            assert response.status_code == 200, response.text
            assert response.json()["service"] == "inroad-agents"
            assert response.json()["timezone"] == "UTC"

            async def unavailable(*args, **kwargs):
                raise RedisConnectionError("redis://person:private@host")

            monkeypatch.setattr(route, "read", unavailable)
            response = await client.get(path, headers=headers(admin, "observability:read"))
            assert response.status_code == 503
            assert response.json()["error"]["code"] == "schedule_unavailable"
            assert "private" not in response.text
    finally:
        app.dependency_overrides.clear()
        await redis.aclose()
