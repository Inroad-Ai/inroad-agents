"""By hand, against the platform model in .env: how often the planner's plan
passes validation for the eval people, and how it differs from the default.
While LANGSMITH_ENABLED is on, the run is also saved for the admin console's Evals tab.

    uv run python -m evals.run_planner
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from app.journeys.playbooks import default_plan
from app.llm.registry import NoUserKeys, platform_choice
from app.llm.roles import AgentRole
from app.observability.context import current_job
from app.observability.langsmith_write import active
from app.observability.recorder import JobSpec, job
from app.observability.writer import writer
from app.planner.planner import make_plan
from evals.record import Case, save_run

PEOPLE = json.loads((Path(__file__).resolve().parent / "people.json").read_text())


async def main() -> None:
    planned = 0
    started = datetime.now(UTC)
    cases: list[Case] = []
    for person in PEOPLE:
        goal = {"id": "g", **person["goal"]}
        began = time.perf_counter()
        # A job of its own, named in the saved run, keeps its calls out of the other views.
        async with job("planner_eval", JobSpec(user_id=None)):
            recorded = current_job.get()
            plan, by = await make_plan(uuid.uuid4(), goal, {}, NoUserKeys())
        took = round(1000 * (time.perf_counter() - began))
        planned += by != "playbook"
        changed = plan.model_dump() != default_plan(goal, {}).model_dump()
        print(f"{person['name']:32} {by:22} missions={len(plan.missions)} changed={changed}")
        cases.append(
            Case(
                name=person["name"],
                passed=by != "playbook",
                reason=None if by != "playbook" else "fell back to the playbook",
                latency_ms=took,
                expected={"journey": person["goal"].get("journey")},
                got={"by": by, "missions": len(plan.missions), "changed": changed},
                job_ids=[str(recorded.id)] if recorded else [],
            )
        )
    print(f"\nplanner used: {planned}/{len(PEOPLE)} (the rest fell back to the playbook)")
    if active():
        await writer.flush()
        choice = platform_choice(AgentRole.PLANNER)
        run_id = save_run(
            kind="planner",
            label=f"Planner, {len(PEOPLE)} people",
            provider=choice.provider,
            model=choice.model,
            started_at=started,
            cases=cases,
        )
        print(f"saved for the admin console: eval run {run_id}")


if __name__ == "__main__":
    asyncio.run(main())
