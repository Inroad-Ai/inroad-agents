"""A user's own model key for an agent role, read from inroad-api for one call."""

from __future__ import annotations

import uuid

from pydantic import SecretStr

from app.connectors.inroad_api.tools import InroadApi
from app.llm.registry import ModelChoice
from app.llm.roles import AgentRole


class ApiKeyResolver:
    def __init__(self, api: InroadApi) -> None:
        self._api = api

    async def user_choice(self, user_id: uuid.UUID, role: AgentRole) -> ModelChoice | None:
        choice = await self._api.llm_choice(user_id, role.value)
        if choice.get("source") != "user":
            return None
        return ModelChoice(
            provider=choice["provider"],
            model=choice["model"],
            api_key=SecretStr(choice["api_key"]),
            source="user",
        )
