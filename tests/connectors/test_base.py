"""ServiceClient: every call signed for its audience and scope, retried only
on 429 and 5xx gateway errors, never following a redirect, and failing
without echoing the upstream body."""

from __future__ import annotations

import httpx
import pytest

from app.connectors.base import ConnectorUnavailable, ServiceClient


class _StubSigner:
    async def __call__(self, *, audience: str, scope: str) -> str:
        return f"{audience}|{scope}"


def _client(handler, base_url: str = "http://svc") -> ServiceClient:
    return ServiceClient(
        base_url,
        "inroad-sourcing",
        _StubSigner(),
        transport=httpx.MockTransport(handler),
        timeout=5.0,
        retry_wait_seconds=0,
    )


async def test_request_signs_for_audience():
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["Authorization"])
        return httpx.Response(200, json={"ok": True})

    response = await _client(handler).request("GET", "/v1/x", scope="research:read")
    assert response.status_code == 200
    assert seen == ["Bearer inroad-sourcing|research:read"]


async def test_retries_503_then_succeeds():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503 if calls == 1 else 200)

    response = await _client(handler).request("GET", "/v1/x", scope="research:read")
    assert (response.status_code, calls) == (200, 2)


async def test_does_not_retry_a_client_error():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(404)

    response = await _client(handler).request("GET", "/v1/x", scope="research:read")
    assert (response.status_code, calls) == (404, 1)


async def test_does_not_follow_redirect():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "http://elsewhere/"})

    response = await _client(handler).request("GET", "/v1/x", scope="research:read")
    assert response.status_code == 302


async def test_gives_up_with_connector_unavailable_and_no_body():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, text="internal secret detail")

    with pytest.raises(ConnectorUnavailable) as caught:
        await _client(handler).request("GET", "/v1/x", scope="research:read")
    assert calls == 3
    assert "secret" not in str(caught.value)


async def test_empty_base_url_is_unavailable():
    with pytest.raises(ConnectorUnavailable):
        await _client(lambda r: httpx.Response(200), base_url="").request(
            "GET", "/v1/x", scope="research:read"
        )
