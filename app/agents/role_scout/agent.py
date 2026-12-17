"""Role Scout: open postings in our job index that match the target roles."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, Field, field_validator

from app.catalog.base import MissionContext, MissionResult, SubAgent


class Brief(BaseModel):
    roles: list[Annotated[str, Field(min_length=2, max_length=100)]] = Field(
        min_length=1, max_length=4
    )
    country: str | None = Field(default=None, pattern=r"^[A-Z]{2}$")

    @field_validator("country", mode="before")
    @classmethod
    def _blank_is_none(cls, value: object) -> object:
        # Models write "" for "no country".
        return None if value == "" else value

    remote: bool = False
    limit: int = Field(default=20, ge=1, le=40)


async def run(ctx: MissionContext, brief: Brief, inputs: list[dict[str, Any]]) -> MissionResult:
    items: list[dict[str, Any]] = []
    for role in brief.roles:
        jobs = await ctx.sourcing.search_jobs(
            q=role, country=brief.country, remote=brief.remote, limit=brief.limit
        )
        if not jobs and brief.country:
            # Nothing open in their country: look everywhere, Fit Judge keeps these as a fallback.
            jobs = await ctx.sourcing.search_jobs(
                q=role, country=None, remote=brief.remote, limit=brief.limit
            )
        for job in jobs:
            items.append(
                {
                    "domain": job["domain"],
                    "matched_role_title": job["title"],
                    "matched_role_url": job["source_url"],
                    "country": job.get("country"),
                    "locations": job.get("locations") or [],
                    "workplace_type": job.get("workplace_type"),
                    "open_jobs": 1,
                    "source": f"sourcing.job_postings:{job['source_url']}",
                }
            )
    return MissionResult(items=items, summary=f"{len(items)} open roles found", sources=len(items))


AGENT = SubAgent(
    name="role_scout",
    label="Finding open roles in our job index",
    description="Open postings that match target role titles. "
    "Brief: roles, country, remote, limit.",
    brief_model=Brief,
    run=run,
)
