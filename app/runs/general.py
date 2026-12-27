"""What a run on a goal outside the four journeys did, in the person's words."""

from __future__ import annotations

from typing import Any

from app.catalog.base import MissionResult
from app.journeys.limits import Limit


def _count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def _by_agent(plan: Any, results: dict[str, MissionResult], agent: str) -> MissionResult | None:
    return next(
        (results[m.id] for m in plan.missions if m.agent == agent and m.id in results), None
    )


def _people_lines(people: MissionResult, drafts: MissionResult | None) -> list[str]:
    found = people.extra.get("people", 0)
    if people.failed:
        lines = ["The people search did not finish this time. Research again to retry it."]
    elif not found:
        lines = ["No one fit well enough to suggest this time."]
    else:
        lines = [f"Found {_count(found, 'person', 'people')} to reach."]
    # Someone an earlier run found may be written to now.
    written = drafts.extra.get("written", 0) if drafts and not drafts.failed else 0
    if written:
        waiting = "It waits" if written == 1 else "They wait"
        lines.append(f"{_count(written, 'message', 'messages')} written. {waiting} for you.")
    elif found and people.extra.get("with_email") == 0:
        lines.append(
            "None has a public email, so no message was written. Connect Hunter or Apollo and "
            "we can look their addresses up."
        )
    return lines


def general_line(plan: Any, results: dict[str, MissionResult], limit: Limit | None) -> str:
    """The limit first when there is one, then companies, people and messages."""
    lines = [limit.say] if limit else []
    saved = _by_agent(plan, results, "match_saver")
    if saved is not None and saved.items:
        lines.append(f"Saved {_count(len(saved.items), 'company', 'companies')} from our data.")
    people = _by_agent(plan, results, "people_search")
    if people is not None:
        lines += _people_lines(people, _by_agent(plan, results, "outreach_handoff"))
    return " ".join(lines)
