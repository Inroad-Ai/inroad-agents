"""Fit Judge: deterministic, explainable scoring of candidates against the
goal. No model. Drops anything without a source (the critic's rule),
anything already saved, and anything under the fit floor."""

from __future__ import annotations

import re
from typing import Annotated, Any

from pydantic import BaseModel, Field

from app.catalog.base import MissionContext, MissionResult, SubAgent
from app.critic.rules import keep

Term = Annotated[str, Field(min_length=2, max_length=100)]


class Brief(BaseModel):
    target_roles: list[Term] = Field(default_factory=list, max_length=6)
    terms: list[Term] = Field(default_factory=list, max_length=6)
    min_score: int = Field(default=40, ge=0, le=100)
    limit: int = Field(default=20, ge=1, le=40)


# Words that carry no meaning in a title or a description.
_STOP = frozenset({"and", "the", "for", "with", "inc", "ltd", "llc", "company", "companies"})


def _words(text: str | None) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in _STOP}


def score(item: dict[str, Any], brief: Brief) -> tuple[int, list[str]]:
    """Relevance first: a role overlap or a description overlap is required,
    and only then do hiring and the overlap's strength add up. The search term
    that found an item is not evidence that it fits."""
    title = _words(item.get("matched_role_title"))
    role_fit = max(
        (len(title & _words(r)) / max(len(_words(r)), 1) for r in brief.target_roles),
        default=0.0,
    )
    described = _words(f"{item.get('name')} {item.get('industry')}")
    term_fit = max(
        (len(described & _words(t)) / max(len(_words(t)), 1) for t in brief.terms),
        default=0.0,
    )
    # A role must match fully (every word of one target role), a description
    # at least half its words: one shared word like "engineer" is not a fit.
    relevant_role = role_fit >= 1.0
    relevant_term = term_fit >= 0.5
    if not (relevant_role or relevant_term):
        return 0, []
    points, reasons = 30, []
    if relevant_role:
        points += 40
        reasons.append(f"Role matches what you are looking for ({item['matched_role_title']})")
    if relevant_term:
        points += int(30 * term_fit)
        reasons.append("Fits the kind of company you described")
    if item.get("open_jobs"):
        points += 15
        reasons.append("Hiring now")
    return min(points, 100), reasons


async def run(ctx: MissionContext, brief: Brief, inputs: list[dict[str, Any]]) -> MissionResult:
    best: dict[str, dict[str, Any]] = {}
    for item in inputs:
        if not keep(item, ctx.saved_domains):
            continue
        value, reasons = score(item, brief)
        if value < brief.min_score:
            continue
        current = best.get(item["domain"])
        if current is None or value > current["fit_score"]:
            best[item["domain"]] = {**item, "fit_score": value, "fit_reasons": reasons}
    ranked = sorted(best.values(), key=lambda i: i["fit_score"], reverse=True)[: brief.limit]
    return MissionResult(items=ranked, summary=f"{len(ranked)} fit your goal", sources=len(ranked))


AGENT = SubAgent(
    name="fit_judge",
    label="Checking fit against your goal",
    description="Rule-based fit score and reasons; drops saved and unsourced items. "
    "Brief: target_roles, terms, min_score, limit.",
    brief_model=Brief,
    run=run,
)
