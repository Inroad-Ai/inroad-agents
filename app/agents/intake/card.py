"""The profile card: what is known about one person during onboarding, and how
each value is known. The model may fill a slot only from a quote of the
person's own words; code checks the quote."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

SLOTS = ("situation", "goal", "field", "place", "constraints")
SlotName = Literal["situation", "goal", "field", "place", "constraints"]
Basis = Literal["told", "verified", "likely", "guess"]
Journey = Literal["job_seeker", "founder", "explore", "meet_people", "general"]
Confidence = Literal["high", "medium", "low"]

MAX_VALUE = 200
MAX_QUOTE = 240
MAX_FACTS = 12


class Slot(BaseModel):
    value: str = Field(max_length=MAX_VALUE)
    basis: Basis
    # The person's own words that show the value. Empty only for a value read from a fact.
    quote: str = Field(default="", max_length=MAX_QUOTE)


class Fact(BaseModel):
    """Something onboarding found, with how sure the lookup is about it."""

    label: str = Field(max_length=40)
    value: str = Field(max_length=MAX_VALUE)
    basis: Basis = "guess"


class Path(BaseModel):
    journey: Journey
    confidence: Confidence
    reason: str = Field(default="", max_length=200)
    label: str = Field(default="", max_length=60)
    who: str = Field(default="", max_length=120)
    where: str = Field(default="", max_length=120)
    industry: str = Field(default="", max_length=120)
    roles: list[str] = Field(default_factory=list, max_length=4)


class Card(BaseModel):
    slots: dict[str, Slot] = Field(default_factory=dict)
    facts: list[Fact] = Field(default_factory=list, max_length=MAX_FACTS)
    # Slots a question was already asked about, in order. Its length is the question count.
    asked: list[str] = Field(default_factory=list, max_length=8)
    path: Path | None = None

    @property
    def questions(self) -> int:
        return len(self.asked)


_SPACE = re.compile(r"\s+")


def squash(text: str) -> str:
    return _SPACE.sub(" ", text).strip().casefold()


def quote_is_in(quote: str, text: str) -> bool:
    """True when the quote appears in the text, ignoring case and spacing."""
    wanted = squash(quote)
    return len(wanted) >= 2 and wanted in squash(text)
