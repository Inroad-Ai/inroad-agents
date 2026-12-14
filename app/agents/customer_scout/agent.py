"""Customer Scout: companies that could buy what a founder sells, from our
own data, one search per customer term."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, Field, field_validator

from app.agents.company_scout.agent import company_item
from app.catalog.base import MissionContext, MissionResult, SubAgent


class Brief(BaseModel):
    terms: list[Annotated[str, Field(min_length=2, max_length=100)]] = Field(
        min_length=1, max_length=4
    )
    country: str | None = Field(default=None, pattern=r"^[A-Z]{2}$")

    @field_validator("country", mode="before")
    @classmethod
    def _blank_is_none(cls, value: object) -> object:
        # Models write "" for "no country".
        return None if value == "" else value

    limit: int = Field(default=15, ge=1, le=30)


async def run(ctx: MissionContext, brief: Brief, inputs: list[dict[str, Any]]) -> MissionResult:
    items: list[dict[str, Any]] = []
    for term in brief.terms:
        for company in await ctx.sourcing.search_companies(
            q=term, country=brief.country, limit=brief.limit
        ):
            items.append({**company_item(company), "matched_term": term})
    return MissionResult(
        items=items, summary=f"{len(items)} possible customers found", sources=len(items)
    )


AGENT = SubAgent(
    name="customer_scout",
    label="Finding possible customers",
    description="Companies that could buy a product, one search per customer type. "
    "Brief: terms, country, limit.",
    brief_model=Brief,
    run=run,
)
