"""Market Mapper: what a founder's possible customers say they struggle with,
read from the proof the customer search found, plus a short read, topics to
write about and one first test. Grounded: a problem whose quote is not one
of the proofs, word for word, is dropped."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from app.llm.factory import structured
from app.llm.registry import ModelChoice
from app.prompts.loader import load_prompt


class Problem(BaseModel):
    problem: str = Field(max_length=200)
    quote: str = Field(max_length=600)
    url: str = Field(max_length=2000)


class Insights(BaseModel):
    problems: list[Problem] = Field(default_factory=list, max_length=6)
    # Introlee's read of the market: inferred, shown as such.
    read: str = Field(default="", max_length=600)
    topics: list[str] = Field(default_factory=list, max_length=6)
    first_test: str = Field(default="", max_length=400)


def ground(found: Insights, data: dict[str, Any]) -> Insights:
    proofs = {
        (" ".join(p["quote"].split()), p["url"])
        for c in data.get("customers", [])
        for p in c.get("proof", [])
    }
    kept = [p for p in found.problems if (" ".join(p.quote.split()), p.url) in proofs]
    return found.model_copy(update={"problems": kept})


async def map_market(choice: ModelChoice, data: dict[str, Any]) -> Insights:
    prompt = load_prompt(
        "market_mapper",
        product=json.dumps(data.get("product"))[:2000],
        customer_types=json.dumps(data.get("customer_types"))[:2000],
        customers=json.dumps(data.get("customers"))[:14000],
        competitors=json.dumps(data.get("competitors"))[:2000],
    )
    answer = await structured(choice, Insights).ainvoke(prompt.text)
    return ground(Insights.model_validate(answer), data)
