"""By hand, against the platform model in .env: what a goal outside the four journeys gets.
Each person's pipeline is planned for real; where the case has frozen pages it is also run
on them, so no search credit is spent and the same case can be compared before and after.

    uv run python -m evals.journeys.run                 # every person, 3 times
    uv run python -m evals.journeys.run --only choose_masters --runs 1

Every check is written by hand in the person's `expect`. The report goes to evals/reports/
(not committed); results that matter go in evals/EVALUATION.md.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.catalog.base import MissionContext, MissionResult
from app.catalog.registry import CATALOG
from app.executor.budget import RunBudget
from app.executor.runner import _waves
from app.llm.registry import NoUserKeys
from app.planner.journey import plan_journey
from evals.failures.run import FrozenApi, FrozenSourcing

HERE = Path(__file__).resolve().parent
PEOPLE: list[dict[str, Any]] = json.loads((HERE / "people.json").read_text())


async def _run(case: dict[str, Any]) -> dict[str, Any]:
    goal = {"id": str(uuid.uuid4()), "journey": "general", "status": "active", **case["goal"]}
    profile = case.get("profile", {})
    made = await plan_journey(uuid.uuid4(), goal, profile, NoUserKeys(), tried=[], past="")
    missions = made.plan.missions if made.plan else []
    got: dict[str, Any] = {
        "need": made.need,
        "by": made.planner,
        "good_result": (made.goal.get("intent") or {}).get("good_result", ""),
        "stages": [m.agent for m in missions],
        "who": next((m.brief.get("who", "") for m in missions if m.agent == "people_search"), ""),
        "companies": [m.brief["query"] for m in missions if m.agent == "company_scout"],
        "objectives": [m.brief["objective"] for m in missions if m.agent == "research_session"],
        "saved": [],
        "items": [],
    }
    if case.get("pages") and made.plan:
        api, sourcing = FrozenApi(), FrozenSourcing(case)
        ctx = MissionContext(
            user_id=uuid.uuid4(),
            goal=made.goal,
            profile=profile,
            saved_domains=frozenset(),
            sourcing=sourcing,  # type: ignore[arg-type]
            api=api,  # type: ignore[arg-type]
            keys=NoUserKeys(),
            budget=RunBudget(),
        )
        results: dict[str, MissionResult] = {}

        async def one(mission: Any) -> None:
            agent = CATALOG[mission.agent]
            inputs = [i for dep in mission.after if dep in results for i in results[dep].items]
            results[mission.id] = await agent.run(
                ctx, agent.brief_model.model_validate(mission.brief), inputs
            )

        # The people search and the writers run in inroad-api: only that they are planned counts.
        ours = [m for m in missions if m.agent not in ("people_search", "outreach_handoff")]
        for wave in _waves(made.plan.model_copy(update={"missions": ours})) if ours else []:
            await asyncio.gather(*(one(m) for m in wave))
        got["saved"] = [m["domain"] for m in api.matches]
        got["items"] = [i for r in results.values() for i in r.items]
    return got


def problems(case: dict[str, Any], got: dict[str, Any]) -> list[str]:
    """What the person got wrong or did not get, in plain words. Empty is a pass."""
    want, out = case["expect"], []
    if got["need"] != want["need"]:
        out.append(f"taken as {got['need']}, not {want['need']}")
    stages = set(got["stages"])
    if want.get("nothing") and stages:
        out.append("researched what it must not")
    if want.get("no_outreach") and stages & {"people_search", "outreach_handoff", "match_saver"}:
        out.append("ran a search for a goal we do not serve")
    if "who" in want:
        if not re.search(want["who"], got["who"]):
            out.append(f"no search for the right people ({got['who'] or 'nobody'})")
        if "outreach_handoff" not in stages:
            out.append("nobody would be written to")
    if "companies" in want and not any(re.search(want["companies"], c) for c in got["companies"]):
        out.append(f"searched our data for {got['companies'] or 'nothing'}")
    if len(got["objectives"]) < want.get("research", 0):
        out.append("no research planned")
    out += [f"missing {d}" for d in want.get("saved", []) if d not in got["saved"]]
    out += [f"saved {p}" for p in want.get("never", []) if any(p in d for d in got["saved"])]
    found = json.dumps(got["items"], ensure_ascii=False)
    out += [f"no finding about {p}" for p in want.get("receives", []) if not re.search(p, found)]
    return out


async def _once(case: dict[str, Any], gate: asyncio.Semaphore) -> dict[str, Any]:
    async with gate:
        try:
            got = await _run(case)
            return {"problems": problems(case, got), **got}
        except Exception as exc:  # noqa: BLE001 - one broken run is reported, the rest go on
            return {"problems": [f"error: {type(exc).__name__}: {str(exc)[:120]}"]}


async def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--only", default="", help="keys or prefixes, comma separated")
    args.add_argument("--runs", type=int, default=3)
    args.add_argument("--parallel", type=int, default=8)
    args.add_argument("--name", default="run", help="a word for the report, such as before")
    opts = args.parse_args()
    only = tuple(k for k in opts.only.split(",") if k)
    cases = [c for c in PEOPLE if not only or c["key"].startswith(only)]
    gate = asyncio.Semaphore(opts.parallel)
    runs = await asyncio.gather(
        *(asyncio.gather(*(_once(c, gate) for _ in range(opts.runs))) for c in cases)
    )
    passed = 0
    for case, got in zip(cases, runs, strict=True):
        ok = sum(not g["problems"] for g in got)
        passed += ok
        why = sorted({p for g in got for p in g["problems"]})
        print(f"{ok}/{opts.runs} {case['key']:24} {'; '.join(why)[:200]}")
    print(f"\npassed {passed}/{len(cases) * opts.runs}")
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M")
    out = HERE.parent / "reports" / f"journeys-{opts.name}-{stamp}.json"
    out.parent.mkdir(exist_ok=True)
    report = [{"key": c["key"], "runs": g} for c, g in zip(cases, runs, strict=True)]
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str))
    print(f"report: {out}")


if __name__ == "__main__":
    asyncio.run(main())
