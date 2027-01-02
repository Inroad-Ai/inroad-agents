"""Live journey evals: does each kind of goal reach the right path, and does the
research it runs come back grounded and relevant? Local only; it calls the real
model, live web search and the running stack, and spends search credit.

Run from inroad-api (it uses inroad-api's code to create users and sign in):

    cd inroad-api && PYTHONPATH=. .venv/bin/python ../inroad-agents/evals/live/journeys.py
    ... journeys.py --only general_masters,general_freelance   # a few cases
    ... journeys.py --parallel=4                               # people run at once (2)

Each person: an account and profile, the recommender asked to route their
sentence, the goal made through the goal route (which starts its research),
one Ask Introlee research question, and then a score:

- routed: the recommender picked the expected path;
- plan: status, research sessions, grounded findings, whether live search was down;
- results: how many, how many read on the web, and the share a model judge
  calls relevant to the goal (the measure for weak keyword matches);
- ask: tools used, live web used, pages cited, error.

The report goes to inroad-agents/evals/reports/.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field
from redis.asyncio import Redis
from sqlalchemy import text

from app.core.llm.provider import get_llm_provider
from app.core.security import create_access_token, hash_password
from app.core.service_tokens import ServiceTokenSigner
from app.core.settings import settings
from app.db import users as users_db
from app.db.session import async_session_factory
from app.schemas.profile import ProfileUpsert
from app.services import agent_capability
from app.services import profile as profile_service

API = "http://127.0.0.1:8000"
AGENTS = "http://127.0.0.1:8003"
REPORTS = Path(__file__).resolve().parents[1] / "reports"

PEOPLE: list[dict[str, Any]] = [
    {
        "key": "job_seeker_ml",
        "about": "Machine learning engineer, 4 years of PyTorch and computer vision, Karachi.",
        "sentence": "Find a remote machine learning engineer job",
        "expect": "job_seeker",
        "profile": {
            "location": "Karachi, PK",
            "target_roles": ["Machine Learning Engineer"],
            "skills": ["PyTorch", "Computer Vision"],
            "work_preference": ["remote"],
        },
        "intent": {},
        "ask": "Search the web: which remote-first companies hired ML engineers from Pakistan "
        "this year? Cite the pages.",
    },
    {
        "key": "founder_clinics",
        "about": "I run CareSlot, booking software for small dental clinics in the UK.",
        "sentence": "Find customers for my dental clinic booking software in the UK",
        "expect": "founder",
        "profile": {"location": "London, GB", "work_preference": ["remote"]},
        "intent": {
            "product": {
                "name": "CareSlot",
                "one_liner": "Online booking and reminders for small dental clinics",
                "description": "Online booking and reminders for small dental clinics",
                "category": "healthcare software",
                "kind": "software",
            },
            "customer_types": [
                {
                    "id": "t1",
                    "kind": "company",
                    "name": "Independent dental clinics",
                    "description": "Small dental practices in the UK",
                    "signals": ["books appointments by phone"],
                    "buyer_titles": ["Practice Manager"],
                }
            ],
            "where": {"scope": "countries", "countries": ["GB"]},
        },
        "ask": "Search the web for UK dental practice groups that opened new clinics this year.",
    },
    {
        "key": "explore_batteries",
        "about": "Mechanical engineer curious about energy storage.",
        "sentence": "Understand the battery recycling industry in Europe",
        "expect": "explore",
        "profile": {"location": "Berlin, DE", "work_preference": ["hybrid"]},
        "intent": {"industry": "battery recycling"},
        "ask": "What are the main battery recycling companies in Europe and what changed "
        "this year? Use the web and cite pages.",
    },
    {
        "key": "meet_climate",
        "about": "Product manager moving into climate tech.",
        "sentence": "Meet product managers at climate tech startups in London",
        "expect": "meet_people",
        "profile": {"location": "London, GB", "work_preference": ["hybrid"]},
        "intent": {"who": "Product managers at climate tech startups", "where": ["London"]},
        "ask": "Find London climate tech events this winter where I could meet product people.",
    },
    {
        "key": "general_freelance",
        "about": "Freelance illustrator in Lahore, editorial and brand work for 5 years.",
        "sentence": "Find freelance clients: design agencies that hire illustrators on contract",
        "expect": "general",
        "profile": {"location": "Lahore, PK", "work_preference": ["remote"]},
        "intent": None,
        "ask": "Search the web for design agencies that publish how freelance illustrators "
        "can join their roster.",
    },
    {
        "key": "general_cofounder",
        "about": "Backend engineer with an idea for invoicing software for clinics.",
        "sentence": "Find a technical co-founder with sales experience for my health startup",
        "expect": "meet_people",
        "profile": {"location": "Dubai, AE", "work_preference": ["hybrid"]},
        "intent": {"who": "A co-founder with sales experience in health software"},
        "ask": "Where do health tech founders look for co-founders online? Use the web.",
    },
    {
        "key": "general_fundraise",
        "about": "Founder of a pre-seed edtech startup in Lahore.",
        "sentence": "Raise a pre-seed round for my edtech startup",
        # Routed to founder (its prompt covers investors), but the founder search finds
        # customers, not investors: the goal is made as general so research can look.
        "expect": "founder",
        "make": "general",
        "profile": {"location": "Lahore, PK", "work_preference": ["onsite"]},
        "intent": None,
        "ask": "Search the web for pre-seed investors that funded edtech startups in Pakistan "
        "in the last two years. Cite pages.",
    },
    {
        "key": "general_masters",
        "about": "Visual designer with a bachelor's in fine arts.",
        "sentence": "Find a research-based master's in Canada",
        "expect": "general",
        "profile": {"location": "Lahore, PK", "work_preference": ["onsite"]},
        "intent": None,
        "ask": "Search the web for thesis-based Master of Design programs in Canada with "
        "funding. Cite the program pages.",
    },
]


class _Verdict(BaseModel):
    number: int = Field(description="The result's number in the list.")
    reason: str = Field(description="One short sentence: how it helps this goal, or why not.")
    helps: str = Field(description='"yes" or "no"')


class _Verdicts(BaseModel):
    verdicts: list[_Verdict]


async def _create(person: dict[str, Any]) -> uuid.UUID:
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
                {"first_name": "Eval", "last_name": person["key"], "email": email}
                | person["profile"]
            ),
        )
        await db.commit()
        return user.id


async def _founder_plan(user_id: uuid.UUID, goal_id: str) -> None:
    capability = await agent_capability.mint(user_id, ttl_seconds=1800)
    token = await ServiceTokenSigner.from_settings()(audience="inroad-agents", scope="plans:write")
    async with httpx.AsyncClient(timeout=20) as c:
        r = await c.post(
            f"{AGENTS}/v1/plans",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "user_id": str(user_id),
                "goal_id": goal_id,
                "journey": "founder",
                "kind": "founder_customers",
                "trigger": "eval",
                "capability": capability,
            },
        )
        r.raise_for_status()


async def _ask(client: httpx.AsyncClient, token: str, text_: str) -> dict[str, Any]:
    seen: dict[str, Any] = {"tools": [], "text": "", "error": None}
    path = f"/api/ask/threads/{uuid.uuid4()}/messages"
    async with client.stream(
        "POST", path, json={"text": text_}, headers={"Authorization": f"Bearer {token}"}
    ) as response:
        if response.status_code != 200:
            return {**seen, "error": f"http_{response.status_code}"}
        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue
            event = json.loads(line[6:])
            if event["type"] == "message.delta":
                seen["text"] += event["text"]
            elif event["type"] in ("tool.completed", "tool.failed"):
                seen["tools"].append(event["tool"])
            elif event["type"] == "error":
                seen["error"] = event["code"]
    return seen


async def _route_and_ask(
    client: httpx.AsyncClient, person: dict[str, Any], user_id: uuid.UUID, goal_id: str | None
) -> dict[str, Any]:
    token = create_access_token(user_id)
    auth = {"Authorization": f"Bearer {token}"}
    routed = (
        await client.post(
            "/api/journey-recommendation",
            json={"goal": person["sentence"], "about": person["about"]},
            headers=auth,
        )
    ).json()
    ask = await _ask(client, token, person["ask"])
    return {
        "key": person["key"],
        "sentence": person["sentence"],
        "user_id": str(user_id),
        "goal_id": goal_id,
        "goal_error": None,
        "expect": person["expect"],
        "routed": routed.get("journey"),
        "label": routed.get("label"),
        "ask": {
            "tools": ask["tools"],
            "web": ask["tools"].count("web_search"),
            "reads": ask["tools"].count("read_page"),
            "cited": len(set(re.findall(r"https?://[^\s)\]>\"']+", ask["text"]))),
            "error": ask["error"],
            "answer": ask["text"][:1500],
        },
        "token": token,
    }


async def _recent(minutes: int) -> list[tuple[dict[str, Any], uuid.UUID, str | None]]:
    """Eval accounts made in the last `minutes`, to score again without new goal runs."""
    by_key = {p["key"]: p for p in PEOPLE}
    async with async_session_factory() as db:
        rows = (
            await db.execute(
                text(
                    "SELECT u.id, u.email, (SELECT g.id FROM goals g WHERE g.user_id = u.id "
                    "ORDER BY g.created_at LIMIT 1) AS goal FROM users u "
                    "WHERE u.email LIKE 'eval-%' "
                    "AND u.created_at > now() - make_interval(mins => :m)"
                ),
                {"m": minutes},
            )
        ).all()
    found = []
    for user_id, email, goal in rows:
        key = email.split("@")[0][len("eval-") : -7]
        if key in by_key:
            found.append((by_key[key], user_id, str(goal) if goal else None))
    return found


async def _start(client: httpx.AsyncClient, person: dict[str, Any]) -> dict[str, Any]:
    user_id = await _create(person)
    token = create_access_token(user_id)
    auth = {"Authorization": f"Bearer {token}"}
    routed = (
        await client.post(
            "/api/journey-recommendation",
            json={"goal": person["sentence"], "about": person["about"]},
            headers=auth,
        )
    ).json()
    intent = person["intent"]
    if intent is None:
        intent = {"what": person["sentence"], "kind": routed.get("label") or ""}
    made = await client.post(
        "/api/goals",
        json={
            "journey": person.get("make", person["expect"]),
            "title": person["sentence"],
            "intent": intent,
        },
        headers=auth,
    )
    goal_id = made.json().get("id") if made.status_code == 201 else None
    if goal_id and person.get("make", person["expect"]) == "founder":
        await _founder_plan(user_id, goal_id)
    ask = await _ask(client, token, person["ask"])
    return {
        "key": person["key"],
        "sentence": person["sentence"],
        "user_id": str(user_id),
        "goal_id": goal_id,
        "goal_error": None if goal_id else made.text[:300],
        "expect": person["expect"],
        "routed": routed.get("journey"),
        "label": routed.get("label"),
        "ask": {
            "tools": ask["tools"],
            "web": ask["tools"].count("web_search"),
            "reads": ask["tools"].count("read_page"),
            "cited": len(set(re.findall(r"https?://[^\s)\]>\"']+", ask["text"]))),
            "error": ask["error"],
            "answer": ask["text"][:1500],
        },
        "token": token,
    }


async def _wait(user_ids: list[str], timeout_s: int = 1500) -> None:
    await asyncio.sleep(10)
    for _ in range(timeout_s // 10):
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
        await asyncio.sleep(10)


async def _judge(sentence: str, items: list[dict[str, Any]]) -> list[bool]:
    if not items:
        return []
    lines = "\n".join(
        f"{i + 1}. {it.get('name')} | {it.get('detail') or ''} | {it.get('why') or ''}"
        for i, it in enumerate(items)
    )
    prompt = (
        f"A person's goal: {sentence}\n\nResults found for it:\n{lines}\n\n"
        "Judge every result by its number. A result helps when it is the kind of thing the "
        "goal is looking for: for someone finding customers, a likely buyer is a yes; for "
        "someone finding a program, a program or the school offering it is a yes. It does "
        "not help when it only shares words with the goal (a web-hosting firm for an "
        "illustrator, an association for someone seeking a degree)."
    )
    # The provider shares the api's HTTP client: closing it would break the next call.
    try:
        verdicts = await get_llm_provider().generate_structured(prompt, _Verdicts)
    except Exception as exc:  # noqa: BLE001 - an unjudged case is reported, not fatal
        print(f"judge failed: {type(exc).__name__}")
        return []
    by_number = {
        v.number: v.helps.strip().lower().startswith(("y", "t")) for v in verdicts.verdicts
    }
    return [by_number.get(i + 1, False) for i in range(len(items))]


async def _score(client: httpx.AsyncClient, started: dict[str, Any]) -> dict[str, Any]:
    u, goal_id = started["user_id"], started["goal_id"]
    async with async_session_factory() as db:
        plans = (
            (
                await db.execute(
                    text(
                        "SELECT p.id, p.status, p.error_code, "
                        "extract(epoch from p.finished_at - p.created_at) AS seconds, "
                        "(SELECT count(*) FROM agents.missions m WHERE m.plan_id = p.id "
                        " AND m.agent = 'research_session') AS sessions, e.summary, e.outcome "
                        "FROM agents.plans p LEFT JOIN agents.episodes e ON e.plan_id = p.id "
                        "WHERE p.user_id = :u ORDER BY p.created_at"
                    ),
                    {"u": u},
                )
            )
            .mappings()
            .all()
        )
        web_found = await db.scalar(
            text(
                "SELECT count(*) FROM companies WHERE user_id = :u AND match_source = 'agent_web'"
            ),
            {"u": u},
        )
    grounded = sum(
        int(n) for p in plans for n in re.findall(r"(\d+) grounded finding", p["summary"] or "")
    )
    items: list[dict[str, Any]] = []
    if goal_id:
        r = await client.get(
            f"/api/goals/{goal_id}/research",
            headers={"Authorization": f"Bearer {create_access_token(uuid.UUID(u))}"},
        )
        if r.status_code == 200:
            body = r.json()
            items = body["results"]["items"]
            summary = body["plan"].get("summary", "")
        else:
            summary = f"research http {r.status_code}"
    else:
        summary = ""
    verdicts = await _judge(started["sentence"], items[:15])
    return {
        **{k: v for k, v in started.items() if k != "token"},
        "routed_ok": started["routed"] == started["expect"],
        "plans": [
            {k: p[k] for k in ("status", "error_code", "seconds", "sessions")} for p in plans
        ],
        "grounded_findings": grounded,
        "web_down": "not available" in summary.lower(),
        "web_partial": "some live web searches failed" in summary.lower(),
        "outcome": summary,
        "results": len(items),
        "results_from_web": web_found,
        "relevant_share": round(sum(verdicts) / len(verdicts), 2) if verdicts else None,
        "results_shown": [
            {"name": it.get("name"), "why": (it.get("why") or "")[:140], "relevant": v}
            for it, v in zip(items, verdicts, strict=False)
        ],
    }


async def main() -> None:
    only = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--only")), "")
    if not only and "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1]
    people = [p for p in PEOPLE if not only or p["key"] in only.split(",")]
    rescore = next(
        (int(a.split("=", 1)[1]) for a in sys.argv[1:] if a.startswith("--rescore-minutes=")), 0
    )
    agent_capability._override = Redis.from_url(settings.redis_url)
    REPORTS.mkdir(exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M")
    async with httpx.AsyncClient(base_url=API, timeout=httpx.Timeout(20, read=600)) as client:
        saved_run = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--from=")), "")
        if saved_run:
            started = json.loads(Path(saved_run).read_text())
        elif rescore:
            recent = [r for r in await _recent(rescore) if r[0] in people]
            started = list(
                await asyncio.gather(*(_route_and_ask(client, p, u, g) for p, u, g in recent))
            )
        else:
            # A few at a time, like real use: the search provider allows about 30 a minute.
            batch = next(
                (int(a.split("=", 1)[1]) for a in sys.argv[1:] if a.startswith("--parallel=")), 2
            )
            started = []
            for i in range(0, len(people), batch):
                group = await asyncio.gather(*(_start(client, p) for p in people[i : i + batch]))
                started += group
                # Kept as it goes, so a failure while scoring loses no run.
                (REPORTS / f"journeys-{stamp}-started.json").write_text(
                    json.dumps(started, indent=2, default=str)
                )
                await _wait([s["user_id"] for s in group])
        scored = [await _score(client, s) for s in started]
    out = REPORTS / f"journeys-{stamp}.json"
    out.write_text(json.dumps(scored, indent=2, default=str))
    print(f"{'case':20} {'routed':16} plan  sess grnd res web relev | ask web/read/cited err")
    for s in scored:
        plan = s["plans"][-1] if s["plans"] else {}
        ask = s["ask"]
        print(
            f"{s['key']:20} {('ok ' if s['routed_ok'] else 'NO ') + str(s['routed']):16} "
            f"{str(plan.get('status'))[:5]:5} {sum(p['sessions'] for p in s['plans']):4} "
            f"{s['grounded_findings']:4} {s['results']:3} {s['results_from_web']:3} "
            f"{s['relevant_share']!s:5} | {ask['web']}/{ask['reads']}/{ask['cited']} "
            f"{ask['error'] or ''}{' WEB DOWN' if s['web_down'] else ''}"
            f"{' some searches failed' if s['web_partial'] else ''}"
        )
    print(f"\nreport: {out}")


if __name__ == "__main__":
    asyncio.run(main())
