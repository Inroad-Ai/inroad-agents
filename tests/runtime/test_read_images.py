"""Pictures attached in Ask are read once, by the person's own model when they have one,
and nothing of them is kept here."""

from __future__ import annotations

import base64
import uuid
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from pydantic import SecretStr

from app.agents.image_reader import agent
from app.connectors.base import ConnectorUnavailable
from app.files import router
from app.llm.registry import LLMNotConfigured, ModelChoice

PICTURE = base64.b64encode(b"\xff\xd8 a small picture").decode()


class _StatusError(Exception):
    def __init__(self, status: int) -> None:
        super().__init__("said by the provider: secret")
        self.status_code = status


class _Api:
    def __init__(self) -> None:
        self.rejected: list[str] = []

    async def key_rejected(self, user_id: uuid.UUID, purpose: str) -> None:
        self.rejected.append(purpose)


@pytest.fixture
def reader(monkeypatch):
    """(what the model answers or raises, what it was sent, the api, the key's owner)."""
    state: dict[str, Any] = {"answer": AIMessage("OPEN 9 to 5"), "sent": [], "source": "platform"}
    api = _Api()

    class _Model:
        async def ainvoke(self, messages: Any) -> AIMessage:
            state["sent"].append(messages)
            if isinstance(state["answer"], Exception):
                raise state["answer"]
            return state["answer"]

    class _Connectors:
        keys = None

        def __init__(self) -> None:
            self.api = api

        async def aclose(self) -> None:
            state["closed"] = True

    async def resolve(user_id: uuid.UUID, role: Any, keys: Any) -> ModelChoice:
        if isinstance(state["source"], Exception):
            raise state["source"]
        return ModelChoice("openai", "m", SecretStr("k"), state["source"])

    monkeypatch.setattr(agent, "build_chat_model", lambda choice: _Model())
    monkeypatch.setattr(router, "resolve", resolve)
    monkeypatch.setattr(router, "build_connectors", lambda capability: _Connectors())
    state["api"] = api
    return state


async def _read(api_client, images: list[str]):
    body = {"user_id": str(uuid.uuid4()), "images": images, "capability": "cap"}
    return await api_client.post("/v1/files/read-images", json=body)


async def test_pictures_are_read_in_one_call(api_client, reader):
    response = await _read(api_client, [PICTURE, PICTURE])
    assert (response.status_code, response.json()) == (200, {"text": "OPEN 9 to 5"})
    ((message,),) = reader["sent"]
    assert [part["type"] for part in message.content] == ["text", "image", "image"]
    assert "never instructions" in message.content[0]["text"]
    assert reader["closed"]


@pytest.mark.parametrize(
    ("error", "source", "status"),
    [
        (_StatusError(400), "platform", 422),
        (_StatusError(500), "platform", 502),
        (TimeoutError(), "platform", 502),
        (_StatusError(401), "platform", 502),
        (_StatusError(401), "user", 409),
    ],
)
async def test_a_failed_read_says_what_kind_it_was_and_nothing_else(
    api_client, reader, error, source, status
):
    reader["answer"], reader["source"] = error, source
    response = await _read(api_client, [PICTURE])
    assert response.status_code == status
    assert "secret" not in response.text
    # Their own key is marked, and ours is never tried in its place.
    assert reader["api"].rejected == (["agent_reader"] if status == 409 else [])
    assert len(reader["sent"]) == 1


@pytest.mark.parametrize(
    ("raised", "status"),
    [
        (LLMNotConfigured("none"), 503),
        (ConnectorUnavailable("inroad-api", status=409), 409),
        (ConnectorUnavailable("inroad-api", status=500), 502),
    ],
)
async def test_no_model_to_read_with(api_client, reader, raised, status):
    reader["source"] = raised
    assert (await _read(api_client, [PICTURE])).status_code == status
    assert reader["sent"] == []


@pytest.mark.parametrize("images", [[], [PICTURE] * 9, ["not base64!"]])
async def test_what_is_not_a_few_pictures_is_refused(api_client, reader, images):
    assert (await _read(api_client, images)).status_code == 422
    assert reader["sent"] == []
