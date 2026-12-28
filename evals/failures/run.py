"""By hand, against the platform model in .env: the failures people really saw, on frozen
web pages, so the same case can be compared before and after a change.

    uv run python -m evals.failures.run                      # every case, 3 times
    uv run python -m evals.failures.run --only ask_nurse_sponsor --runs 1
    uv run python -m evals.failures.run --actions            # what people tell Ask to do
    uv run python -m evals.failures.run --shows              # files, tables, charts, diagrams

The model is real and costs money; search, pages and our own data come from cases.json, so
no search credit is spent. Every check is written by hand in the case's `expect`, never
judged by a model: ours once accepted a founder's competitors as customers. The report
goes to evals/reports/ (not committed); results that matter go in evals/EVALUATION.md.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import re
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from redis.asyncio import Redis

from app.agents.concierge.files import outline
from app.agents.concierge.graph import MAX_STEPS, build_graph
from app.agents.concierge.tools import TurnDeps, build_tools
from app.agents.session import agent as session
from app.catalog.base import MissionContext
from app.context.builder import ContextPack
from app.conversations import approvals
from app.conversations import repository as conversations_repository
from app.conversations.service import _system_prompt
from app.core.settings import settings
from app.executor.budget import RunBudget
from app.llm.factory import build_chat_model
from app.llm.output import text_of
from app.llm.registry import NoUserKeys, platform_choice
from app.llm.roles import AgentRole
from app.streaming.emitter import Emitter

HERE = Path(__file__).resolve().parent
CASES: list[dict[str, Any]] = json.loads((HERE / "cases.json").read_text())
# What people tell Ask to do. Its own set, so the failures' score stays comparable.
ACTIONS: list[dict[str, Any]] = json.loads((HERE / "actions.json").read_text())
# Questions about attached files, and when Ask should draw something.
SHOWS: list[dict[str, Any]] = json.loads((HERE / "shows.json").read_text())
_DRAWN = ("table", "chart", "diagram")
# A table or a code block in the answer's own text.
_IN_TEXT = re.compile(r"^\s*\|?[\s:|-]*---[\s:|-]*\|[\s:|-]*$|```", re.MULTILINE)


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{4,}", text.lower())}


class FrozenSourcing:
    """The case's own pages and companies behind the calls agents make to inroad-sourcing."""

    def __init__(self, case: dict[str, Any]) -> None:
        self.pages = {p["url"]: p for p in case.get("pages", [])}
        self.companies = case.get("companies", [])
        self.jobs = case.get("jobs", [])
        self.searches: list[str] = []
        self.reads: list[str] = []

    async def web_search(self, query: str, max_results: int = 8) -> dict[str, Any]:
        self.searches.append(query)
        # A company's own site comes up only when the search names the company.
        shown = [
            p
            for p in self.pages.values()
            if not p.get("hidden") or p["title"].split(" | ")[0].lower() in query.lower()
        ]
        shown.sort(key=lambda p: -len(_words(query) & _words(p["title"] + p["text"])))
        results = [
            {"url": p["url"], "title": p["title"], "description": " ".join(p["text"].split())[:160]}
            for p in shown[:max_results]
        ]
        return {"results": results, "unavailable": False}

    async def read_page(self, url: str) -> dict[str, Any]:
        page = self.pages.get(url)
        if page is None:
            return {"url": url, "title": None, "text": "", "outcome": "failed"}
        if not page.get("hidden"):
            self.reads.append(url)
        return {"url": url, "title": page["title"], "text": page["text"], "outcome": "read"}

    async def save_findings(self, findings: list[dict[str, Any]]) -> dict[str, Any]:
        return {"accepted": len(findings), "rejected": 0}

    async def search_companies(
        self, q: str = "", country: str | None = None, hiring: bool = False, **_: Any
    ) -> list[dict[str, Any]]:
        wanted = _words(q)
        return [
            c
            for c in self.companies
            if wanted & _words(f"{c['name']} {c['industry']}")
            and country in (None, c["country"])
            and (c["open_jobs"] or not hiring)
        ]

    async def search_jobs(
        self, q: str = "", country: str | None = None, remote: bool = False, **_: Any
    ) -> list[dict[str, Any]]:
        wanted = _words(q)
        return [
            j
            for j in self.jobs
            if wanted & _words(j["title"])
            and country in (None, j["country"])
            and (j["workplace_type"] == "remote" or not remote)
        ]

    async def company(self, domain: str) -> dict[str, Any] | None:
        return next((c for c in self.companies if c["domain"] == domain), None)


class FrozenApi:
    """Keeps what would have reached the person."""

    def __init__(self, workspace: dict[str, Any] | None = None) -> None:
        self._workspace = workspace or {}
        self.matches: list[dict[str, Any]] = []
        self.people: list[dict[str, Any]] = []

    async def save_matches(
        self, user_id: Any, goal_id: Any, matches: Any, run_id: Any
    ) -> list[str]:
        self.matches += matches
        return [str(uuid.uuid4()) for _ in matches]

    async def found_people(self, user_id: Any, goal_id: Any, people: Any) -> int:
        self.people += people
        return len(people)

    async def goal_results(self, user_id: Any, goal_id: Any) -> dict[str, Any]:
        return {"status": "none", "items": []}

    async def workspace(self, user_id: Any, goal_id: Any, search: str = "") -> dict[str, Any]:
        found: dict[str, Any] = copy.deepcopy(self._workspace)
        for rows in ("companies", "people", "customers"):
            found[rows] = [r for r in found[rows] if search.lower() in json.dumps(r).lower()]
        return found


class _Events:
    """An event log that keeps the approval cards and what was drawn."""

    redis = None

    def __init__(self) -> None:
        self.cards: list[str] = []
        self.blocks: list[dict[str, Any]] = []

    async def append(self, stream_key: str, event: Any) -> int:
        if event.type == "approval.required":
            self.cards.append(event.approval_id)
        elif event.type == "block" and event.block["kind"] in _DRAWN:
            self.blocks.append(event.block)
        return 0


class _Failing:
    """The real model, down for `times` calls once `after_reads` pages were read."""

    def __init__(self, model: Any, sourcing: FrozenSourcing, after_reads: int, times: int) -> None:
        self._model, self._sourcing = model, sourcing
        self._after, self._left = after_reads, [times]

    def bind_tools(self, tools: Any, **kwargs: Any) -> _Failing:
        bound = _Failing(self._model.bind_tools(tools, **kwargs), self._sourcing, self._after, 0)
        bound._left = self._left
        return bound

    async def ainvoke(self, messages: Any) -> Any:
        if len(self._sourcing.reads) >= self._after and self._left[0] > 0:
            self._left[0] -= 1
            raise RuntimeError("the model is down (frozen case)")
        return await self._model.ainvoke(messages)


def _goal(case: dict[str, Any]) -> dict[str, Any]:
    return {"id": str(uuid.uuid4()), "status": "active", "priority": 1, **case["goal"]}


# What each person's files hold, in place of the table that keeps them.
_FILES: dict[uuid.UUID, list[dict[str, Any]]] = {}


async def _open_frozen(
    db: Any, *, user_id: uuid.UUID, thread_id: str, ref: str
) -> dict[str, Any] | None:
    return next((f for f in _FILES[user_id] if f["ref"] == ref), None)


async def run_ask(case: dict[str, Any], redis: Redis) -> dict[str, Any]:
    sourcing, goal, user = FrozenSourcing(case), _goal(case), uuid.uuid4()
    pack = ContextPack(
        user_id=user, profile=case.get("profile", {}), goals=[goal], saved_domains=frozenset()
    )
    events = _Events()
    emitter = Emitter(events, "eval")  # type: ignore[arg-type]
    api, viewing = FrozenApi(case.get("workspace")), case.get("viewing")
    tools: Any = type("Tools", (), {"sourcing": sourcing, "api": api, "keys": NoUserKeys()})
    files = [
        {**f, "ref": f"f{at}", "upload_id": str(at), "outline": outline(f)}
        for at, f in enumerate(case.get("files", []), start=1)
    ]
    _FILES[user] = files
    conversations_repository.open_file = _open_frozen  # type: ignore[assignment]
    deps = TurnDeps(
        user_id=user,
        db=None,  # type: ignore[arg-type]
        redis=redis,
        tools=tools,
        pack=pack,
        emitter=emitter,
        focus_goal_id=goal["id"],
        viewing=viewing,
        said=case["question"],
        files=files,
    )
    graph = build_graph(
        build_chat_model(platform_choice(AgentRole.CONCIERGE)),
        build_tools(deps),
        InMemorySaver(),
        emitter,
        _system_prompt(pack, [], [], goal["id"], viewing, files, {f["upload_id"] for f in files}),
        seen=deps.seen,
    )
    final: dict[str, Any] = {}
    for question in [*case.get("first", []), case["question"]]:
        # Only the last answer is judged.
        events.blocks.clear()
        final = await graph.ainvoke(
            {"messages": [HumanMessage(question)]},
            {"configurable": {"thread_id": "eval"}, "recursion_limit": MAX_STEPS},
        )
    acts: list[dict[str, Any]] = []
    for card in events.cards:
        taken = await approvals.take(redis, user_id=user, approval_id=card)
        assert taken is not None
        payload = taken["payload"]
        acts += payload.get("actions") or [{"do": taken["kind"], **payload}]
    answer = text_of(final["messages"][-1])
    return {
        "answer": answer,
        "searches": sourcing.searches,
        "acts": acts,
        "blocks": events.blocks,
    }


async def run_session(case: dict[str, Any], redis: Redis) -> dict[str, Any]:
    sourcing, api = FrozenSourcing(case), FrozenApi()
    ctx = MissionContext(
        user_id=uuid.uuid4(),
        goal=_goal(case),
        profile=case.get("profile", {}),
        saved_domains=frozenset(),
        sourcing=sourcing,  # type: ignore[arg-type]
        api=api,  # type: ignore[arg-type]
        redis=redis,
        keys=NoUserKeys(),
        budget=RunBudget(),
    )
    real = session._model
    down: dict[str, int] = case.get("model_fails") or {}

    async def model(c: MissionContext) -> Any:
        return _Failing(await real(c), sourcing, down["after_reads"], down["times"])

    if down:
        session._model = model  # type: ignore[assignment]  # a stand-in for this case only
    try:
        result = await session.run(ctx, session.Brief(objective=case["objective"]), [])
        items, summary, extra = result.items, result.summary, result.extra
    except Exception as exc:  # noqa: BLE001 - a crashed session is what the runner records as failed
        items, summary, extra = [], f"crashed: {type(exc).__name__}", {}
    finally:
        session._model = real
    return {
        "items": items,
        "matches": [m["domain"] for m in api.matches],
        "people": [
            " | ".join(str(p.get(k) or "") for k in ("name", "title", "org")) for p in api.people
        ],
        "summary": summary,
        "dropped": extra.get("dropped", 0),
    }


def problems(case: dict[str, Any], got: dict[str, Any]) -> list[str]:
    """What the person got wrong or did not get, in plain words. Empty is a pass."""
    want, out = case["expect"], []
    if case["kind"] == "act":
        left = [a for a in got["acts"] if a["do"] not in case.get("also", [])]
        for wanted in want["acts"]:
            match = next((a for a in left if wanted.items() <= a.items()), None)
            if match is None:
                out.append(f"no card to {wanted['do']}")
            else:
                left.remove(match)
        out += [f"a card to {a['do']} nobody asked for" for a in left]
        saved = [m["domain"] for a in got["acts"] for m in a.get("matches", [])]
        out += [f"did not save {d}" for d in case.get("saves", []) if d not in saved]
        return out + [f"answer lacks {p!r}" for p in want["says"] if not _in(p, got["answer"])]
    if case["kind"] == "show":
        return _problems_shown(want, got)
    if case["kind"] == "ask":
        if "searched" in want and bool(got["searches"]) != want["searched"]:
            out.append("did not check the web" if want["searched"] else "searched for nothing")
        out += [f"answer lacks {p!r}" for p in want.get("says", []) if not _in(p, got["answer"])]
        return out
    companies = [i for i in got["items"] if i["kind"] == "company"]
    out += [f"missing {d}" for d in want.get("companies", []) if d not in got["matches"]]
    seen = got["matches"] + [f"{c.get('domain')} {c['name']}" for c in companies]
    out += [f"saved {p}" for p in want.get("never", []) if any(_in(p, s) for s in seen)]
    out += [f"missing {p}" for p in want.get("people", []) if not _any(p, got["people"])]
    out += [f"saved {p}" for p in want.get("never_people", []) if _any(p, got["people"])]
    if len(got["items"]) < want.get("kept", 0):
        out.append("kept nothing")
    received = [json.dumps(i, ensure_ascii=False) for i in got["items"]]
    out += [f"no finding about {p}" for p in want.get("receives", []) if not _any(p, received)]
    if want.get("none") and (got["matches"] or got["people"]):
        out.append("saved something off topic")
    return out


def _problems_shown(want: dict[str, Any], got: dict[str, Any]) -> list[str]:
    """A kind written "?table" may be shown or not."""
    out = []
    drawn = [b["kind"] for b in got["blocks"]]
    asked = [k for k in want["shows"] if not k.startswith("?")]
    allowed = {k.lstrip("?") for k in want["shows"]}
    if (asked and set(drawn) != set(asked)) or set(drawn) - allowed:
        shown = " and ".join(sorted(set(drawn))) or "nothing"
        out.append(f"showed {shown}, not {' and '.join(asked) or 'nothing'}")
    held = json.dumps(got["blocks"], ensure_ascii=False)
    out += [f"not in it: {p!r}" for p in want.get("holds", []) if not _in(p, held)]
    if want.get("checked") and not all(b["checked"] for b in got["blocks"]):
        out.append("its figures were not checked")
    if any(re.search(r"\b(get|work|read|web|search)_\w+", b["source"]) for b in got["blocks"]):
        out.append("its source names a tool")
    if _IN_TEXT.search(got["answer"]):
        out.append("drew it in plain text")
    out += [f"answer lacks {p!r}" for p in want.get("says", []) if not _in(p, got["answer"])]
    return out + [f"a card to {a['do']} nobody asked for" for a in got["acts"]]


def _in(pattern: str, text: str) -> bool:
    return re.search(pattern, text) is not None


def _any(pattern: str, texts: list[str]) -> bool:
    return any(_in(pattern, t) for t in texts)


async def _once(case: dict[str, Any], redis: Redis, gate: asyncio.Semaphore) -> dict[str, Any]:
    async with gate:
        try:
            got = await (run_session if case["kind"] == "session" else run_ask)(case, redis)
            return {"problems": problems(case, got), **got}
        except Exception as exc:  # noqa: BLE001 - one broken run is reported, the rest go on
            return {"problems": [f"error: {type(exc).__name__}: {str(exc)[:120]}"]}


async def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--only", default="", help="case keys or prefixes, comma separated")
    args.add_argument("--runs", type=int, default=3)
    args.add_argument("--parallel", type=int, default=6)
    args.add_argument("--name", default="", help="a word for the report, such as before")
    args.add_argument("--actions", action="store_true", help="what people tell Ask to do")
    args.add_argument("--shows", action="store_true", help="files, tables, charts, diagrams")
    opts = args.parse_args()
    only = tuple(k for k in opts.only.split(",") if k)
    chosen = ACTIONS if opts.actions else SHOWS if opts.shows else CASES
    cases = [c for c in chosen if not only or c["key"].startswith(only)]
    redis = Redis.from_url(settings.redis_url)
    gate = asyncio.Semaphore(opts.parallel)
    runs = await asyncio.gather(
        *(asyncio.gather(*(_once(c, redis, gate) for _ in range(opts.runs))) for c in cases)
    )
    await redis.aclose()
    passed: Counter[str] = Counter()
    for case, got in zip(cases, runs, strict=True):
        ok = sum(not g["problems"] for g in got)
        passed[_journey(case)] += ok
        why = sorted({p for g in got for p in g["problems"]})
        print(f"{ok}/{opts.runs} {case['key']:26} {'; '.join(why)[:150]}")
    total = len(cases) * opts.runs
    dropped = sum(g.get("dropped", 0) for got in runs for g in got)
    kept = sum(len(g.get("items", [])) for got in runs for g in got)
    print()
    for journey, count in sorted(Counter(map(_journey, cases)).items()):
        print(f"{journey:12} {passed[journey]}/{count * opts.runs}")
    print(f"\npassed {passed.total()}/{total}; findings kept {kept}, dropped {dropped}")
    out = HERE.parent / "reports" / f"failures-{opts.name or 'run'}-{_stamp()}.json"
    out.parent.mkdir(exist_ok=True)
    report = [{"key": c["key"], "runs": g} for c, g in zip(cases, runs, strict=True)]
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str))
    print(f"report: {out}")


def _journey(case: dict[str, Any]) -> str:
    return str((case.get("goal") or {}).get("journey") or "none")


def _stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%d-%H%M")


if __name__ == "__main__":
    asyncio.run(main())
