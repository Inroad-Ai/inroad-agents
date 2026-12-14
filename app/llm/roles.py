from __future__ import annotations

from enum import StrEnum


class AgentRole(StrEnum):
    """One model setting per role. The values are inroad-api's LLM purposes."""

    CONCIERGE = "agent_concierge"
    PLANNER = "agent_planner"
    WRITER = "agent_writer"
    READER = "agent_reader"
