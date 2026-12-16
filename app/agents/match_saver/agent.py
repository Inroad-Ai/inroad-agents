"""Saves the best fits as matches on the goal, through inroad-api, so they
show on the existing companies and Today screens."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.catalog.base import MissionContext, MissionResult, SubAgent


class Brief(BaseModel):
    limit: int = Field(default=10, ge=1, le=20)


def _clip(value: Any, limit: int) -> str | None:
    return str(value)[:limit] if value else None


def _web_url(value: Any) -> str | None:
    """inroad-api refuses any other scheme for the whole batch; drop it instead."""
    url = str(value or "")
    return url[:2000] if url.lower().startswith(("http://", "https://")) else None


async def run(ctx: MissionContext, brief: Brief, inputs: list[dict[str, Any]]) -> MissionResult:
    goal_id = ctx.goal.get("id")
    chosen = inputs[: brief.limit]
    if not chosen or goal_id is None:
        return MissionResult(items=[], summary="Nothing to save")
    matches = [
        {
            "domain": item["domain"],
            "matched_role_title": _clip(item.get("matched_role_title"), 300),
            "matched_role_url": _web_url(item.get("matched_role_url")),
            "fit_score": item.get("fit_score"),
            "fit_reasons": [str(r)[:300] for r in item.get("fit_reasons", [])[:10]],
            "match_source": "agents",
        }
        for item in chosen
    ]
    ids = await ctx.api.save_matches(ctx.user_id, goal_id, matches, ctx.run_id)
    return MissionResult(items=chosen, summary=f"{len(ids)} companies saved to your goal")


AGENT = SubAgent(
    name="match_saver",
    label="Saving the best matches to your goal",
    description="Saves top fits as matches on the goal. Brief: limit.",
    brief_model=Brief,
    run=run,
)
