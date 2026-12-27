"""The request and response of one intake turn."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

from app.agents.intake import agent
from app.agents.intake.card import Card, Fact, Journey
from app.agents.intake.rules import NextQuestion


class TurnIn(BaseModel):
    card: Card = Field(default_factory=Card)
    answer: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=agent.MAX_ANSWER),
    ]
    question: str = Field(default="", max_length=300)
    facts: list[Fact] = Field(default_factory=list, max_length=12)


class OptionOut(BaseModel):
    journey: Journey
    label: str
    reason: str


class TurnOut(BaseModel):
    card: Card
    done: bool
    question: NextQuestion | None = None
    outcome: Literal["confident", "assumed", "options"] | None = None
    journey: Journey | None = None
    label: str = ""
    reason: str = ""
    details: dict[str, str | list[str]] = Field(default_factory=dict)
    options: list[OptionOut] = Field(default_factory=list)
    dropped: int = 0
