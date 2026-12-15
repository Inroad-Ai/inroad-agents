"""Journey Recommender: which of Inroad's four paths fits what a person wrote
they want, and why in one line, or that the sentence is too thin to tell. It
only recommends; the person accepts it or picks another path."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.llm.factory import structured
from app.llm.registry import ModelChoice
from app.prompts.loader import load_prompt

Journey = Literal["job_seeker", "founder", "explore", "meet_people"]
NEEDS_MORE = "Add a little more: what you do and what you want from the next few months."


class Recommendation(BaseModel):
    journey: Journey
    # False when the sentence says nothing about what the person wants (gibberish,
    # one word with no meaning): no path is recommended then.
    clear: bool
    reason: str = Field(max_length=200)


async def recommend(choice: ModelChoice, goal: str) -> dict[str, Any]:
    prompt = load_prompt("journey_recommender", goal=goal.strip()[:600])
    found = Recommendation.model_validate(
        await structured(choice, Recommendation).ainvoke(prompt.text)
    )
    if not found.clear or not found.reason.strip():
        return {"journey": None, "clear": False, "reason": NEEDS_MORE}
    return {"journey": found.journey, "clear": True, "reason": found.reason.strip()}
