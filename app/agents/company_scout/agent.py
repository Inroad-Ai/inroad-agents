"""Company Scout: companies in our own data (register leads, job index) that
match a description."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.catalog.base import MissionContext, MissionResult, SubAgent


class Brief(BaseModel):
    query: str = Field(min_length=2, max_length=100)
    country: str | None = Field(default=None, pattern=r"^[A-Z]{2}$")

    @field_validator("country", mode="before")
    @classmethod
    def _blank_is_none(cls, value: object) -> object:
        # Models write "" for "no country".
        return None if value == "" else value

    hiring: bool = False
    limit: int = Field(default=20, ge=1, le=40)


def company_item(company: dict[str, Any]) -> dict[str, Any]:
    return {
        "domain": company["domain"],
        "name": company.get("name"),
        "industry": company.get("industry"),
        "country": company.get("country"),
        "open_jobs": company.get("open_jobs", 0),
        "source": f"sourcing.companies:{company['domain']}",
    }


async def run(ctx: MissionContext, brief: Brief, inputs: list[dict[str, Any]]) -> MissionResult:
    found = await ctx.sourcing.search_companies(
        q=brief.query, country=brief.country, hiring=brief.hiring, limit=brief.limit
    )
    widened = False
    if not found and brief.hiring:
        # "Hiring" comes from our job index, which covers few companies; their own
        # careers pages are read when they are researched, so keep the field and place.
        found = await ctx.sourcing.search_companies(
            q=brief.query, country=brief.country, hiring=False, limit=brief.limit
        )
        widened = True
    items = [company_item(c) for c in found]
    summary = f"{len(items)} companies found"
    if widened and items:
        summary += " (not shown as hiring in our job index; their careers pages are checked next)"
    return MissionResult(items=items, summary=summary, sources=len(items))


AGENT = SubAgent(
    name="company_scout",
    label="Searching our company data",
    description="Companies matching a description or industry. "
    "Brief: query, country, hiring, limit.",
    brief_model=Brief,
    run=run,
)
