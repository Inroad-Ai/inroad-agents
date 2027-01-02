"""Live scenarios: seed people with goals, run the agents on them, and score
what came back. Local only; it calls the real model and the running stack.

Run from inroad-api (it uses inroad-api's code to create users and sign in):

    cd inroad-api && PYTHONPATH=. .venv/bin/python ../inroad-agents/evals/live/scenarios.py

Each person: an account and profile, one goal, two Ask Introlee turns (an
introduction, then a question) with every approval accepted, and one goal
run: a hand-off for job seekers, an agents plan for founders. The report goes
to inroad-agents/evals/reports/.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from redis.asyncio import Redis
from sqlalchemy import text

from app.core.security import create_access_token, hash_password
from app.core.service_tokens import ServiceTokenSigner
from app.core.settings import settings
from app.db import users as users_db
from app.db.session import async_session_factory
from app.goals import service as goals_service
from app.goals.schemas import GoalCreate
from app.schemas.profile import ProfileUpsert
from app.services import agent_capability
from app.services import profile as profile_service

API = "http://127.0.0.1:8000"
AGENTS = "http://127.0.0.1:8003"
REPORTS = Path(__file__).resolve().parents[1] / "reports"


def _type(i: str, name: str, description: str, signals: list[str]) -> dict[str, Any]:
    return {
        "id": i,
        "kind": "company",
        "name": name,
        "description": description,
        "signals": signals,
        "buyer_titles": ["Head of Operations"],
    }


def _product(name: str, one_liner: str, category: str) -> dict[str, Any]:
    return {
        "name": name,
        "one_liner": one_liner,
        "description": one_liner,
        "category": category,
        "kind": "software",
    }


PEOPLE: list[dict[str, Any]] = [
    {
        "key": "js_backend_payments",
        "first": "Sara",
        "last": "Khan",
        "location": "London, UK",
        "profile": {
            "target_roles": ["Backend Engineer"],
            "skills": ["Python", "Payments"],
            "work_preference": ["remote"],
        },
        "goal": {"journey": "job_seeker", "title": "Backend engineer role in fintech"},
        "intro": "I'm a backend engineer with 5 years in payments, mostly Python and Postgres. "
        "I live in London and want remote work. Please remember that.",
        "question": "Find open backend engineer roles in your job index, and fintech companies "
        "in the UK that are hiring.",
    },
    {
        "key": "js_ml_engineer",
        "first": "Bilal",
        "last": "Ahmed",
        "location": "Karachi, PK",
        "profile": {
            "target_roles": ["Machine Learning Engineer"],
            "skills": ["PyTorch", "Computer Vision"],
            "work_preference": ["remote"],
        },
        "goal": {"journey": "job_seeker", "title": "Remote machine learning engineer role"},
        "intro": "I'm a machine learning engineer working on computer vision with PyTorch for "
        "3 years, based in Karachi. I only want remote roles.",
        "question": "Find open machine learning engineer roles in your job index.",
    },
    {
        "key": "js_data_scientist",
        "first": "Mei",
        "last": "Lin",
        "location": "Berlin, DE",
        "profile": {
            "target_roles": ["Data Scientist"],
            "skills": ["Machine Learning", "Python"],
            "work_preference": ["onsite"],
        },
        "goal": {"journey": "job_seeker", "title": "Data scientist in healthcare"},
        "intro": "I'm a data scientist in Berlin. I've built machine learning models for "
        "hospitals and want to stay in healthcare.",
        "question": "Show me healthcare companies in Germany from your data.",
    },
    {
        "key": "founder_fintech_api",
        "first": "Ayesha",
        "last": "Raza",
        "location": "London, UK",
        "profile": {},
        "goal": {
            "journey": "founder",
            "title": "First customers for Ledgerly",
            "intent": {
                "product": _product(
                    "Ledgerly", "Automatic payment reconciliation for finance teams", "Fintech"
                ),
                "customer_types": [
                    _type("t1", "Fintech", "Payments and lending companies", ["many transactions"]),
                    _type("t2", "Financial services", "Banks and brokers", ["reconciliation work"]),
                ],
                "where": {"scope": "countries", "countries": ["GB"]},
            },
        },
        "intro": "I'm building Ledgerly, automatic payment reconciliation for finance teams. "
        "I sell to fintech and financial services companies in the UK.",
        "question": "Which UK fintech companies in your data could buy Ledgerly?",
    },
    {
        "key": "founder_game_analytics",
        "first": "Omar",
        "last": "Farooq",
        "location": "Lahore",
        "profile": {},
        "goal": {
            "journey": "founder",
            "title": "Studios for PlayMetrics",
            "intent": {
                "product": _product(
                    "PlayMetrics", "Player analytics for game studios", "Analytics"
                ),
                "customer_types": [
                    _type("t1", "Video game", "Game development studios", ["live games"])
                ],
                "where": {"scope": "worldwide"},
            },
        },
        "intro": "I run PlayMetrics, player analytics for game studios, and I sell worldwide.",
        "question": "Find video game studios in your data.",
    },
    {
        "key": "founder_healthcare_booking",
        "first": "Hina",
        "last": "Malik",
        "location": "Leeds",
        "profile": {},
        "goal": {
            "journey": "founder",
            "title": "Clinics for CareSlot",
            "intent": {
                "product": _product(
                    "CareSlot", "Online appointment booking for clinics", "Healthcare software"
                ),
                "customer_types": [
                    _type("t1", "Healthcare", "Clinics and care providers", ["appointments"])
                ],
                "where": {"scope": "countries", "countries": ["GB"]},
            },
        },
        "intro": "I'm building CareSlot, online booking for clinics, for UK healthcare providers.",
        "question": "Which UK healthcare companies are in your data?",
    },
]


async def _create(person: dict[str, Any]) -> tuple[uuid.UUID, uuid.UUID]:
    async with async_session_factory() as db:
        email = f"eval-{person['key']}-{uuid.uuid4().hex[:6]}@example.com"
        user = await users_db.create_user(
            db, email=email, hashed_password=hash_password("Eval-pass-123"), email_verified=True
        )
        await db.commit()
        await profile_service.save_profile(
            db,
            user_id=user.id,
            data=ProfileUpsert.model_validate(
                {
                    "first_name": person["first"],
                    "last_name": person["last"],
                    "email": email,
                    "location": person["location"],
                    **person["profile"],
                }
            ),
        )
        goal = await goals_service.create_goal(
            db,
            user_id=user.id,
            body=GoalCreate(
                journey=person["goal"]["journey"],
                title=person["goal"]["title"],
                intent=person["goal"].get("intent", {}),
            ),
        )
        await db.commit()
        return user.id, goal.id


async def _ask(
    client: httpx.AsyncClient,
    token: str,
    thread: str,
    text: str,
    resume: tuple[str, str] | None = None,
) -> dict[str, Any]:
    path = f"/api/ask/threads/{thread}/" + ("resume" if resume else "messages")
    body = {"approval_id": resume[0], "decision": resume[1]} if resume else {"text": text}
    seen: dict[str, Any] = {"tools": [], "approvals": [], "text": "", "error": None, "items": 0}
    async with client.stream(
        "POST", path, json=body, headers={"Authorization": f"Bearer {token}"}
    ) as response:
        if response.status_code != 200:
            seen["error"] = f"http_{response.status_code}"
            return seen
        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue
            event = json.loads(line[6:])
            kind = event["type"]
            if kind == "message.delta":
                seen["text"] += event["text"]
            elif kind == "tool.completed":
                seen["tools"].append(f"{event['tool']}: {event['summary']}")
            elif kind == "tool.failed":
                seen["tools"].append(f"{event['tool']}: FAILED")
            elif kind == "approval.required":
                seen["approvals"].append((event["approval_id"], event["block"]["title"]))
            elif kind == "block" and event["block"].get("kind") == "items":
                seen["items"] += len(event["block"]["items"])
            elif kind == "error":
                seen["error"] = event["code"]
    return seen


async def _founder_plan(user_id: uuid.UUID, goal_id: uuid.UUID) -> None:
    capability = await agent_capability.mint(user_id, ttl_seconds=1800)
    token = await ServiceTokenSigner.from_settings()(audience="inroad-agents", scope="plans:write")
    async with httpx.AsyncClient(timeout=20) as c:
        r = await c.post(
            f"{AGENTS}/v1/plans",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "user_id": str(user_id),
                "goal_id": str(goal_id),
                "journey": "founder",
                "kind": "founder_customers",
                "trigger": "eval",
                "capability": capability,
            },
        )
        r.raise_for_status()


async def _run_person(client: httpx.AsyncClient, person: dict[str, Any]) -> dict[str, Any]:
    user_id, goal_id = await _create(person)
    token = create_access_token(user_id)
    thread = f"eval-{uuid.uuid4().hex[:16]}"
    result: dict[str, Any] = {
        "key": person["key"],
        "user_id": str(user_id),
        "goal_id": str(goal_id),
        "journey": person["goal"]["journey"],
    }
    intro = await _ask(client, token, thread, person["intro"])
    decisions = []
    for approval_id, title in intro["approvals"]:
        outcome = await _ask(client, token, thread, "", resume=(approval_id, "approve"))
        decisions.append({"title": title, "error": outcome["error"]})
    question = await _ask(client, token, thread, person["question"])
    result["ask"] = {"intro": intro, "approved": decisions, "question": question}
    if person["goal"]["journey"] == "job_seeker":
        r = await client.post(
            f"/api/goals/{goal_id}/runs",
            json={"kind": "company_match"},
            headers={"Authorization": f"Bearer {token}"},
        )
        result["run_started"] = r.status_code
    else:
        await _founder_plan(user_id, goal_id)
        result["run_started"] = 202
    return result


async def _wait_for_plans(user_ids: list[str], timeout_s: int = 600) -> None:
    for _ in range(timeout_s // 5):
        async with async_session_factory() as db:
            open_plans = await db.scalar(
                text(
                    "SELECT count(*) FROM agents.plans WHERE user_id = ANY(CAST(:u AS uuid[])) "
                    "AND status IN ('pending', 'running')"
                ),
                {"u": user_ids},
            )
        if not open_plans:
            return
        await asyncio.sleep(5)


def _grounded(items: list[dict[str, Any]]) -> float:
    return sum(1 for i in items if i.get("source")) / len(items) if items else 1.0


async def _score(result: dict[str, Any]) -> dict[str, Any]:
    u = result["user_id"]
    async with async_session_factory() as db:
        plan = (
            (
                await db.execute(
                    text(
                        "SELECT id, status, planner_model, error_code, "
                        "extract(epoch from finished_at - created_at) AS seconds "
                        "FROM agents.plans WHERE user_id = :u ORDER BY created_at DESC LIMIT 1"
                    ),
                    {"u": u},
                )
            )
            .mappings()
            .first()
        )
        missions = (
            (
                await db.execute(
                    text(
                        "SELECT m.agent, m.status, a.payload FROM agents.missions m "
                        "LEFT JOIN agents.artifacts a ON a.id = m.output_artifact_ids[1] "
                        "WHERE m.user_id = :u ORDER BY m.created_at"
                    ),
                    {"u": u},
                )
            )
            .mappings()
            .all()
        )
        facts = await db.scalar(
            text(
                "SELECT count(*) FROM agents.memory_facts "
                "WHERE user_id = :u AND status = 'confirmed'"
            ),
            {"u": u},
        )
        saved = (
            (
                await db.execute(
                    text(
                        "SELECT domain, fit_score, fit_reasons FROM companies WHERE user_id = :u "
                        "AND match_source = 'agents' ORDER BY fit_score DESC NULLS LAST"
                    ),
                    {"u": u},
                )
            )
            .mappings()
            .all()
        )
        run = (
            (
                await db.execute(
                    text(
                        "SELECT status, handed_off_to FROM pipeline_runs WHERE user_id = :u "
                        "ORDER BY created_at DESC LIMIT 1"
                    ),
                    {"u": u},
                )
            )
            .mappings()
            .first()
        )
    per_agent = {}
    judged: list[dict[str, Any]] = []
    for m in missions:
        items = (m["payload"] or {}).get("items", [])
        per_agent[m["agent"]] = {
            "status": m["status"],
            "items": len(items),
            "grounded": round(_grounded(items), 2),
        }
        if m["agent"] == "fit_judge":
            judged = items
    ask_q = result["ask"]["question"]
    return {
        **result,
        "plan": dict(plan) if plan else None,
        "missions": per_agent,
        "fits": [
            {"domain": i["domain"], "score": i.get("fit_score"), "reasons": i.get("fit_reasons")}
            for i in judged[:10]
        ],
        "saved_matches": [dict(s) for s in saved],
        "api_run": dict(run) if run else None,
        "memory_confirmed": facts,
        "ask_tools_used": ask_q["tools"],
        "ask_items_shown": ask_q["items"],
        "ask_error": ask_q["error"] or result["ask"]["intro"]["error"],
    }


async def main() -> None:
    agent_capability._override = Redis.from_url(settings.redis_url)
    async with httpx.AsyncClient(base_url=API, timeout=httpx.Timeout(20, read=180)) as client:
        results = [await _run_person(client, p) for p in PEOPLE]
    await _wait_for_plans([r["user_id"] for r in results])
    scored = [await _score(r) for r in results]
    REPORTS.mkdir(exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M")
    (REPORTS / f"scenarios-{stamp}.json").write_text(json.dumps(scored, indent=2, default=str))
    for s in scored:
        plan = s["plan"] or {}
        print(f"\n== {s['key']} ({s['journey']})")
        print(
            f"   plan: {plan.get('status')} by {plan.get('planner_model')} "
            f"in {round(plan.get('seconds') or 0)}s  error={plan.get('error_code')}"
        )
        print(f"   missions: {s['missions']}")
        print(
            f"   kept by fit judge: {len(s['fits'])}  saved matches: {len(s['saved_matches'])}  "
            f"api run: {s['api_run']}"
        )
        for f in s["fits"][:3]:
            print(f"     - {f['domain']} {f['score']} {f['reasons']}")
        print(
            f"   ask: tools={s['ask_tools_used']} items={s['ask_items_shown']} "
            f"memory_confirmed={s['memory_confirmed']} error={s['ask_error']}"
        )
    print(f"\nreport: {REPORTS / f'scenarios-{stamp}.json'}")


if __name__ == "__main__":
    asyncio.run(main())
