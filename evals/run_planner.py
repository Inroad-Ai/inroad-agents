"""By hand, against the platform model in .env: how often the planner's plan
passes validation for the eval people, and how it differs from the default.

    uv run python -m evals.run_planner
"""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path

from app.journeys.playbooks import default_plan
from app.llm.registry import NoUserKeys
from app.planner.planner import make_plan

PEOPLE = json.loads((Path(__file__).resolve().parent / "people.json").read_text())


async def main() -> None:
    planned = 0
    for person in PEOPLE:
        goal = {"id": "g", **person["goal"]}
        plan, by = await make_plan(uuid.uuid4(), goal, {}, NoUserKeys())
        planned += by != "playbook"
        changed = plan.model_dump() != default_plan(goal, {}).model_dump()
        print(f"{person['name']:32} {by:22} missions={len(plan.missions)} changed={changed}")
    print(f"\nplanner used: {planned}/{len(PEOPLE)} (the rest fell back to the playbook)")


if __name__ == "__main__":
    asyncio.run(main())
