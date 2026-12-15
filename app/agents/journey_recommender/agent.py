"""Journey Recommender: which of Inroad's four paths fits a person, from what
they wrote about themselves and what they want, and what onboarding found about
them; why in one line, or that it is too thin to tell. It only recommends; the
person accepts it or picks another path."""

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


async def recommend(
    choice: ModelChoice,
    goal: str,
    *,
    about: str = "",
    facts: dict[str, str] | None = None,
) -> dict[str, Any]:
    """`about` is who they are in their words; `facts` what was found about them
    (role, company, skills from their resume or public profiles)."""
    known = "\n".join(f"- {k}: {v}" for k, v in list((facts or {}).items())[:12])
    prompt = load_prompt(
        "journey_recommender",
        goal=goal.strip()[:600] or "not given",
        about=about.strip()[:600] or "not given",
        facts=known or "nothing yet",
    )
    found = Recommendation.model_validate(
        await structured(choice, Recommendation).ainvoke(prompt.text)
    )
    if not found.clear or not found.reason.strip():
        return {"journey": None, "clear": False, "reason": NEEDS_MORE}
    return {"journey": found.journey, "clear": True, "reason": found.reason.strip()}
