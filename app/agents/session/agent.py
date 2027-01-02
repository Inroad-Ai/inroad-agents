"""Research Session: one free objective worked with a few tools over the live web and
our own data. Whatever the model says is checked by code: a finding is kept only when its
page was read in this session and its quote is on that page, and a company is saved only
with its own website (site.py). What is kept is saved where the journey reads it, and the
public facts join the shared pool. Findings are reported, and shown to the person, as they
are found: a slow page delays nobody, and a model that goes down costs only what it had not
reported yet."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections import Counter
from typing import Any, Literal
from urllib.parse import urlsplit

from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.runnables import Runnable
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, ValidationError

from app.agents.session.site import held_site, host_of, known_site, named_for, searched_site
from app.catalog.base import MissionContext, MissionResult, SubAgent
from app.core.logging import exception_fields
from app.executor.budget import RunBudget
from app.llm.budget import BudgetExceeded, LLMBudget
from app.llm.factory import build_chat_model
from app.llm.registry import resolve
from app.llm.roles import AgentRole
from app.observability.callback import watch_tools
from app.prompts.loader import load_prompt

logger = logging.getLogger(__name__)

MAX_STEPS = 12
# Pages of the first search read side by side before the model plans anything. One that
# takes longer is left for the model to read itself: sourcing keeps it once it is read.
OPENING_READS = 4
OPENING_READ_SECONDS = 8.0
# What the model is shown of a page; the whole page is kept to check quotes against.
SHOWN_CHARS = 5000
# Where a journey keeps what a session found. A job search goal shows only what its own
# scoring chose, so companies found here are pooled and listed, never put on it unjudged.
SAVES_COMPANIES = frozenset({"founder", "explore", "general"})
SAVES_PEOPLE = frozenset({"meet_people", "general"})
SPENT = "The allowance for this is spent. Report what you have."
LAST_STEP = "This is your last step: call report now with everything not reported yet, done true."
# A provider's own retries ran first; past this the model is down, not slow.
MAX_MODEL_ERRORS = 2
RETRY_WAIT_SECONDS = 3.0
# Web searches one session may spend finding the site of a company named on another page.
MAX_SITE_SEARCHES = 4
# What of the person's profile a session may see: what a search needs, nothing that names them.
PROFILE_FIELDS = ("target_roles", "skills", "location", "work_preference", "seniority")


def plain_url(url: str) -> bool:
    """A web address with nothing after the path: a page can ask for any address, and
    a query string or fragment is how data would be carried out to it."""
    parts = urlsplit(url)
    return (
        parts.scheme in ("http", "https")
        and bool(parts.hostname)
        and not (parts.query or parts.fragment or parts.username or parts.password)
    )


# Fits one line of the steps list.
MAX_LABEL_CHARS = 90


class Brief(BaseModel):
    objective: str = Field(min_length=8, max_length=300)


class Finding(BaseModel):
    kind: Literal["company", "person", "fact"]
    name: str = Field(min_length=2, max_length=200)
    quote: str = Field(min_length=8, max_length=600)
    url: str = Field(max_length=2000)
    why: str = Field(default="", max_length=400)
    domain: str | None = Field(default=None, max_length=253)
    org: str | None = Field(default=None, max_length=160)
    org_domain: str | None = Field(default=None, max_length=253)
    title: str | None = Field(default=None, max_length=160)
    # For a company: its niche in a few words ("children's book publishing"), so search finds it.
    industry: str | None = Field(default=None, max_length=80)
    # What the company is to the goal: customer or competitor when it sells a product
    # (founder), wanted or other when it is a goal of its own kind (general).
    relation: Literal["customer", "competitor", "wanted", "other"] | None = None


_SAME = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
    }
)


def _squash(text: str) -> str:
    """Text as compared for a quote: page extraction puts inline elements on their own
    lines ("as\nintegrative\n, rather"), and models straighten quotes and dashes."""
    flat = " ".join(text.translate(_SAME).split()).lower()
    return re.sub(r" ([,.;:!?)])", r"\1", flat)


# A quote may skip words with "...", but each part must be long enough to mean
# something and near the one before it, so parts of two passages never make one quote.
_SKIP = re.compile(r"\.{3,}|\u2026")
MIN_PART_WORDS = 4
MAX_SKIPPED_CHARS = 400


def _quoted_on(quote: str, page: str) -> bool:
    """`quote` is on `page`, both squashed. Models end a copied passage with their own
    full stop, and shorten a long one with "..."; neither makes a true quote false."""
    parts = [part.strip(" .,;:!?\"'-") for part in _SKIP.split(quote)]
    parts = [part for part in parts if part]
    if len(parts) < 2:
        return bool(parts) and parts[0] in page
    if any(len(part.split()) < MIN_PART_WORDS for part in parts):
        return False
    return _in_order(parts, page)


def _in_order(parts: list[str], page: str) -> bool:
    start = page.find(parts[0])
    while start >= 0:
        end = start + len(parts[0])
        for part in parts[1:]:
            at = page.find(part, end, end + MAX_SKIPPED_CHARS + len(part))
            if at < 0:
                break
            end = at + len(part)
        else:
            return True
        start = page.find(parts[0], start + 1)
    return False


def ground(findings: list[dict[str, Any]], pages: dict[str, str]) -> list[Finding]:
    """The findings whose page this session read and whose quote is on it; a person's
    quote must name them. Anything malformed is dropped, never repaired."""
    return _ground(findings, pages)[0]


def _ground(
    findings: list[dict[str, Any]], pages: dict[str, str]
) -> tuple[list[Finding], Counter[str]]:
    kept: list[Finding] = []
    dropped: Counter[str] = Counter()
    for raw in findings:
        try:
            finding = Finding.model_validate(raw)
        except ValueError:
            dropped["malformed"] += 1
            continue
        if reason := _ungrounded(finding, pages.get(finding.url)):
            dropped[reason] += 1
        else:
            kept.append(finding)
    return kept, dropped


def _ungrounded(finding: Finding, text: str | None) -> str | None:
    """Why this finding cannot be kept, or None."""
    if text is None:
        return "page_not_read"
    quote, page = _squash(finding.quote), _squash(text)
    if not _quoted_on(quote, page):
        return "quote_not_on_page"
    if finding.kind == "person":
        if not _has_words(quote, finding.name):
            return "not_named_in_quote"
        if not _tied_to_page(finding, quote, page):
            return "person_not_tied_to_page"
    if finding.kind == "company" and not _has_words(page, finding.name):
        return "not_named_on_page"
    return None


def _has_words(text: str, phrase: str | None) -> bool:
    """`phrase` as whole words in already squashed `text`: "Sam" is not in "Samsung"."""
    words = _squash(phrase or "")
    return bool(words) and re.search(rf"(?<!\w){re.escape(words)}(?!\w)", text) is not None


def _tied_to_page(finding: Finding, quote: str, page: str) -> bool:
    """A person is vouched for only when their org, its domain or their title is on the
    page, not just their name: a name alone matches namesakes."""
    return any(
        _has_words(text, claim)
        for claim in (finding.org, finding.org_domain, finding.title)
        for text in (quote, page)
    )


def _same_page(url: str) -> str:
    """An address as compared: models drop or add its last slash and "www."."""
    return url.strip().rstrip("/").replace("://www.", "://", 1)


def _goal_text(goal: dict[str, Any]) -> str:
    return json.dumps({k: goal.get(k) for k in ("journey", "title", "intent")})[:2000]


async def _model(ctx: MissionContext) -> BaseChatModel:
    return build_chat_model(await resolve(ctx.user_id, AgentRole.READER, ctx.keys))


class _Session:
    def __init__(self, ctx: MissionContext) -> None:
        self.ctx = ctx
        self.budget: RunBudget = ctx.budget or RunBudget()
        self.pages: dict[str, str] = {}
        # The addresses a search returned, best first: the only ones a page may be read at.
        self.urls: dict[str, None] = {}
        self.reported: list[dict[str, Any]] = []
        self.shown: set[tuple[str, str]] = set()
        self.done = False
        self.site_searches = MAX_SITE_SEARCHES
        self.stopped_early = False
        self.model_errors = 0

    async def web_search(self, query: str) -> str:
        if not self.budget.spend("searches"):
            return SPENT
        found = await self.ctx.sourcing.web_search(query)
        if found.get("unavailable"):
            self.budget.web_failed += 1
            return "Live web search is not available right now. Use our own data."
        self.budget.web_ok += 1
        results = found.get("results", [])[:8]
        self.urls |= dict.fromkeys(r["url"] for r in results)
        lines = [
            f"{i}. {r.get('title') or ''} | {r['url']} | {(r.get('description') or '')[:200]}"
            for i, r in enumerate(results, start=1)
        ]
        return "\n".join(lines) or "No results."

    async def read_page(self, url: str) -> str:
        if url not in self.urls or not plain_url(url):
            return "Read only the exact addresses a search of yours returned."
        if not self.budget.spend("reads"):
            return SPENT
        page = await self.ctx.sourcing.read_page(url)
        text = page.get("text") or ""
        if page.get("outcome") not in ("read", "cached", None) or not text:
            return "That page could not be read."
        self.pages[url] = text
        return f"{page.get('title') or ''}\n{text[:SHOWN_CHARS]}"

    async def search_companies(self, query: str, country: str = "", hiring: bool = False) -> str:
        rows = await self.ctx.sourcing.search_companies(
            q=query, country=country or None, hiring=hiring, limit=10
        )
        return (
            "\n".join(
                f"{r['domain']} | {r.get('name') or ''} | {r.get('industry') or ''} | "
                f"{r.get('country') or ''} | open jobs {r.get('open_jobs', 0)}"
                for r in rows
            )
            or "No companies."
        )

    async def search_jobs(self, query: str, country: str = "", remote: bool = False) -> str:
        rows = await self.ctx.sourcing.search_jobs(
            q=query, country=country or None, remote=remote, limit=10
        )
        return "\n".join(f"{r['domain']} | {r['title']} | {r['source_url']}" for r in rows) or (
            "No open roles."
        )

    async def get_company(self, domain: str) -> str:
        company = await self.ctx.sourcing.company(domain)
        return json.dumps(company)[:3000] if company else "Not in our data."

    async def report(self, findings: list[Any], done: bool = True) -> str:
        read = {_same_page(url): url for url in self.pages}
        for finding in findings:
            raw = finding.model_dump() if isinstance(finding, BaseModel) else finding
            if isinstance(raw, dict) and isinstance(raw.get("url"), str):
                raw = {**raw, "url": read.get(_same_page(raw["url"]), raw["url"])}
            if raw not in self.reported:
                self.reported.append(raw)
        self.done = done
        await self.show()
        return "Reported." if done else "Saved. Carry on, and do not report these again."

    async def show(self) -> None:
        """Shows the person what is solid so far, each finding once. A company whose own site
        is not found yet is shown all the same: it is true, and only saving it needs a site."""
        if self.ctx.on_found is None:
            return
        solid = _for_goal(
            str(self.ctx.goal.get("journey") or ""), ground(self.reported, self.pages)
        )
        new = [f for f in solid if (_squash(f.name), f.url) not in self.shown]
        self.shown |= {(_squash(f.name), f.url) for f in new}
        if new:
            await self.ctx.on_found([f.model_dump(exclude_none=True) for f in new])

    async def own_site(self, f: Finding, look_up: bool) -> str | None:
        """The website of the company in `f`, never the site that only wrote about it. A
        lookup that fails costs the site, not the finding."""
        seen = sorted((host_of(u) for u in self.urls), key=lambda h: h != f.domain)
        if site := known_site(f.name, f.url, self.pages[f.url], seen):
            return site
        if not look_up:
            return None
        try:
            if site := await held_site(f.name, self.ctx.sourcing):
                return site
            if self.site_searches <= 0 or not self.budget.spend("searches"):
                return None
            self.site_searches -= 1
            return await searched_site(f.name, f.industry, self.ctx.sourcing)
        except Exception as exc:  # noqa: BLE001 - the finding is kept without its site
            logger.warning("session.site_failed", extra={"extra_fields": exception_fields(exc)})
            return None

    def tools(self) -> list[StructuredTool]:
        def make(fn: Any, name: str, description: str, schema: type[BaseModel]) -> StructuredTool:
            return StructuredTool.from_function(
                coroutine=fn, name=name, description=description, args_schema=schema
            )

        class _Query(BaseModel):
            query: str = Field(max_length=200)

        class _Url(BaseModel):
            url: str = Field(max_length=2000)

        class _Companies(BaseModel):
            query: str = Field(max_length=200)
            country: str = Field(default="", max_length=2)
            hiring: bool = False

        class _Jobs(BaseModel):
            query: str = Field(max_length=200)
            country: str = Field(default="", max_length=2)
            remote: bool = False

        class _Domain(BaseModel):
            domain: str = Field(max_length=253)

        class _Report(BaseModel):
            # Typed, so the model is held to each field; an untyped list came back garbled.
            findings: list[Finding] = Field(max_length=20)
            done: bool = True

        return [
            make(self.web_search, "web_search", "Search the live web for pages.", _Query),
            make(self.read_page, "read_page", "Read one page's text.", _Url),
            make(
                self.search_companies,
                "search_companies",
                "Search companies in our own data.",
                _Companies,
            ),
            make(self.search_jobs, "search_jobs", "Search open roles in our own data.", _Jobs),
            make(self.get_company, "get_company", "What our data holds on one company.", _Domain),
            make(
                self.report,
                "report",
                "Save findings, each with kind, name, quote, url, why and, for a company, "
                "domain, industry (its niche in a few words) and, on a founder or general "
                "goal, relation; for a person, org, org_domain and title. done false saves "
                "them and carries on; done true ends the session.",
                _Report,
            ),
        ]


async def _reply(
    bound: Runnable[LanguageModelInput, AIMessage], messages: list[BaseMessage], session: _Session
) -> AIMessage | None:
    """The model's next message. When it stays down: None if something was already reported,
    so that is kept, and the error itself if there is nothing to show."""
    while True:
        try:
            return await bound.ainvoke(messages)
        except Exception as exc:  # noqa: BLE001 - retried, then raised or recorded
            session.model_errors += 1
            logger.warning("session.model_error", extra={"extra_fields": exception_fields(exc)})
            if session.model_errors > MAX_MODEL_ERRORS:
                if not session.reported:
                    raise
                session.stopped_early = True
                return None
            await asyncio.sleep(RETRY_WAIT_SECONDS * session.model_errors)


async def _open(model: BaseChatModel, session: _Session, objective: str) -> str | None:
    """Searches for the objective in its own words and reads the best pages side by side,
    each reported on its own, so the first results wait for neither the model's plan nor the
    slowest page. Returns what the model is told was done, or None when nothing was."""
    query = objective[:200]
    try:
        listed = await session.web_search(query)
    except Exception as exc:  # noqa: BLE001 - the model still searches for itself
        logger.warning("session.opening_failed", extra={"extra_fields": exception_fields(exc)})
        return None
    urls = [u for u in session.urls if plain_url(u)][:OPENING_READS]
    if not urls:
        return None
    system = load_prompt(
        "research_page", objective=objective, goal=_goal_text(session.ctx.goal)
    ).text
    await asyncio.gather(*(_read_out(model, session, system, url) for url in urls))
    return load_prompt(
        "research_opening",
        query=query,
        results=listed,
        pages="\n".join(f"- {url}" for url in session.pages) or "none",
        reported="\n".join(f"- {f.get('name')}" for f in session.reported) or "nothing yet",
    ).text


async def _read_out(model: BaseChatModel, session: _Session, system: str, url: str) -> None:
    """Reads one page and reports what it gives. A page that fails costs only itself."""
    report = next(t for t in session.tools() if t.name == "report")
    try:
        text = await asyncio.wait_for(session.read_page(url), OPENING_READ_SECONDS)
        if url not in session.pages:
            return
        reply = await model.bind_tools([report]).ainvoke(
            [SystemMessage(system), HumanMessage(f"PAGE {url}\n{text}")]
        )
        for call in reply.tool_calls:
            if call["name"] == report.name:
                await report.ainvoke({**call["args"], "done": False})
    except Exception as exc:  # noqa: BLE001 - the other pages, and the loop, go on
        logger.warning("session.page_failed", extra={"extra_fields": exception_fields(exc)})


async def _use(tools: dict[str, StructuredTool], call: ToolCall) -> ToolMessage:
    tool = tools.get(call["name"])
    try:
        content = await tool.ainvoke(call["args"]) if tool else "Unknown tool."
    except ValidationError as exc:
        # The model's own arguments: saying which field is wrong lets it call again.
        fields = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:3]
        )
        logger.warning("session.tool_args", extra={"extra_fields": {"tool": call["name"]}})
        content = f"Those arguments were not valid ({fields}). Fix them and call again."
    except Exception as exc:  # noqa: BLE001 - the model is told, the session goes on
        logger.warning(
            "session.tool_failed",
            extra={"extra_fields": {"tool": call["name"], **exception_fields(exc)}},
        )
        content = "That tool failed. Carry on without it."
    return ToolMessage(content=str(content), tool_call_id=call["id"])


async def _loop(
    model: BaseChatModel, session: _Session, system: str, objective: str, opening: str | None
) -> None:
    tools = {t.name: t for t in session.tools()}
    watch_tools(tools.values())
    bound = model.bind_tools(list(tools.values()))
    messages: list[BaseMessage] = [SystemMessage(system), HumanMessage(objective)]
    if opening:
        messages.append(HumanMessage(opening))
    calls_left = LLMBudget(MAX_STEPS)
    while not session.done:
        try:
            calls_left.reserve()
        except BudgetExceeded:
            return
        if calls_left.used == calls_left.max_calls:
            messages.append(HumanMessage(LAST_STEP))
        reply = await _reply(bound, messages, session)
        if reply is None:
            return
        messages.append(reply)
        if not getattr(reply, "tool_calls", None):
            return
        # Side by side: several pages asked for at once are read at once. Kept in the order asked.
        messages += await asyncio.gather(*(_use(tools, call) for call in reply.tool_calls))


def _match(finding: Finding) -> dict[str, Any]:
    return {
        "domain": finding.domain,
        "matched_role_title": None,
        "matched_role_url": None,
        "fit_score": None,
        "fit_reasons": [finding.why or finding.quote][:1],
        "match_source": "agent_web",
    }


async def _settle(session: _Session, kept: list[Finding]) -> list[Finding]:
    """Every company with its own website. One whose site is not found is still true and
    worth showing, so it stays as a fact: it is never saved under someone else's site.
    Only the sites of companies the goal keeps are looked up: each look-up is paid."""
    journey = str(session.ctx.goal.get("journey") or "")
    sites: dict[str, str | None] = {}
    settled: list[Finding] = []
    for f in kept:
        if f.kind == "company":
            name = _squash(f.name)
            if name not in sites:
                sites[name] = await session.own_site(f, look_up=_belongs(journey, f))
            site = sites[name]
            f = f.model_copy(update={"domain": site, "kind": "company" if site else "fact"})
        elif f.org_domain and not (f.org and named_for(f.org, f.org_domain)):
            f = f.model_copy(update={"org_domain": None})
        settled.append(f)
    return _once_each(settled)


def _once_each(found: list[Finding]) -> list[Finding]:
    first: dict[tuple[str, str], Finding] = {}
    for f in found:
        key = (f.kind, f.domain or _squash(f.name))
        if f.kind == "fact":
            key = (f.kind, f"{_squash(f.name)} {_squash(f.quote)}")
        first.setdefault(key, f)
    return list(first.values())


async def _pool(ctx: MissionContext, kept: list[Finding]) -> None:
    pool = [
        {
            "kind": f.kind,
            "name": f.name,
            "domain": f.domain,
            "quote": f.quote,
            "url": f.url,
            "country": None,
            "industry": f.industry if f.kind == "company" else None,
        }
        for f in kept
        if f.kind != "person"
    ]
    if pool:
        await ctx.sourcing.save_findings(pool)


def _belongs(journey: str, f: Finding) -> bool:
    """Whether a company is a result for the goal. A founder's goal holds likely customers
    only. A goal of its own kind drops what the session itself says is not wanted."""
    if journey == "founder":
        return f.relation == "customer"
    if journey == "general":
        return f.relation not in ("competitor", "other")
    return True


def _for_goal(journey: str, kept: list[Finding]) -> list[Finding]:
    """A company that does not belong on the goal stays as something found out."""
    return [
        f.model_copy(update={"kind": "fact"})
        if f.kind == "company" and not _belongs(journey, f)
        else f
        for f in kept
    ]


async def _save(ctx: MissionContext, kept: list[Finding]) -> dict[str, int]:
    journey = str(ctx.goal.get("journey") or "")
    goal_id = ctx.goal.get("id")
    companies = [f for f in kept if f.kind == "company"]
    saved = {"companies": len(companies), "people": 0}
    if companies and journey in SAVES_COMPANIES and goal_id:
        await ctx.api.save_matches(ctx.user_id, goal_id, [_match(f) for f in companies], None)
    people = [f for f in kept if f.kind == "person"]
    if people and journey in SAVES_PEOPLE and goal_id:
        saved["people"] = await ctx.api.found_people(
            ctx.user_id,
            goal_id,
            [
                {
                    "name": f.name,
                    "title": f.title,
                    "org": f.org,
                    "org_domain": f.org_domain,
                    "why": f.why or None,
                    "quote": f.quote,
                    "url": f.url,
                }
                for f in people
            ],
        )
    return saved


async def run(ctx: MissionContext, brief: Brief, inputs: list[dict[str, Any]]) -> MissionResult:
    session = _Session(ctx)
    if not session.budget.spend("sessions"):
        return MissionResult(items=[], summary="No research allowance left")
    prompt = load_prompt(
        "research_session",
        objective=brief.objective,
        goal=_goal_text(ctx.goal),
        profile=json.dumps({k: ctx.profile[k] for k in PROFILE_FIELDS if k in ctx.profile})[:1500],
    )
    model = await _model(ctx)
    opening = await _open(model, session, brief.objective)
    await _loop(model, session, prompt.text, brief.objective, opening)
    grounded, why = _ground(session.reported, session.pages)
    kept = await _settle(session, grounded)
    await _pool(ctx, kept)
    kept = _for_goal(str(ctx.goal.get("journey") or ""), kept)
    saved = await _save(ctx, kept)
    dropped = why.total()
    if dropped:
        logger.info("session.dropped", extra={"extra_fields": dict(why)})
    return MissionResult(
        items=[f.model_dump(exclude_none=True) for f in kept],
        summary=(
            f"{len(kept)} grounded finding{'' if len(kept) == 1 else 's'}"
            + (f", {dropped} dropped as unverified" if dropped else "")
            + (", stopped early" if session.stopped_early else "")
        ),
        sources=len(session.pages),
        extra={
            **saved,
            "facts": sum(1 for f in kept if f.kind == "fact"),
            "dropped": dropped,
            "dropped_why": dict(why),
            "stopped_early": session.stopped_early,
            "objective": brief.objective,
        },
    )


def _label(brief: Brief) -> str:
    """The objective as a step's name, cut at a word when it is long."""
    text = " ".join(brief.objective.split()).rstrip(".")
    if len(text) <= MAX_LABEL_CHARS:
        return text
    return text[: MAX_LABEL_CHARS - 3].rsplit(" ", 1)[0].rstrip(" ,;:-") + "..."


AGENT = SubAgent(
    name="research_session",
    label="Researching the web and our data",
    description="A free research session with one objective, live web and our data. "
    "Brief: objective (one sentence).",
    brief_model=Brief,
    run=run,
    label_of=_label,
)
