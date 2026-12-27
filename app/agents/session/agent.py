"""Research Session: one free objective worked with a few tools over the live web and
our own data. Whatever the model says is checked by code: a finding is kept only when its
page was read in this session and its quote is on that page. What is kept is saved where
the journey reads it, and the public facts join the shared pool."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Literal
from urllib.parse import urlsplit

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, ValidationError

from app.catalog.base import MissionContext, MissionResult, SubAgent
from app.core.logging import exception_fields
from app.executor.budget import RunBudget
from app.llm.budget import BudgetExceeded, LLMBudget
from app.llm.factory import build_chat_model
from app.llm.registry import resolve
from app.llm.roles import AgentRole
from app.prompts.loader import load_prompt

logger = logging.getLogger(__name__)

MAX_STEPS = 12
# What the model is shown of a page; the whole page is kept to check quotes against.
SHOWN_CHARS = 5000
# Where a journey keeps what a session found. A job search goal shows only what its own
# scoring chose, so companies found here are pooled and listed, never put on it unjudged.
SAVES_COMPANIES = frozenset({"founder", "explore", "general"})
SAVES_PEOPLE = frozenset({"meet_people", "general"})
SPENT = "The allowance for this is spent. Report what you have."
# What of the person's profile a session may see: what a search needs, nothing that names them.
PROFILE_FIELDS = ("target_roles", "skills", "location", "work_preference", "seniority")


def _host(url: str) -> str:
    return (urlsplit(url).hostname or "").lower().removeprefix("www.")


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
    kept: list[Finding] = []
    for raw in findings:
        try:
            finding = Finding.model_validate(raw)
        except ValueError:
            continue
        text = pages.get(finding.url)
        quote = _squash(finding.quote)
        if text is None or not _quoted_on(quote, _squash(text)):
            continue
        if finding.kind == "person" and not _has_words(quote, finding.name):
            continue
        kept.append(finding)
    return kept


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


def vet(kept: list[Finding], pages: dict[str, str]) -> list[Finding]:
    """What may be saved: a company only on its own site (as for the shared pool), a person
    only when something beyond their name is on the page they were found on."""
    out: list[Finding] = []
    for f in kept:
        if f.kind == "company" and (not f.domain or _host(f.url) != f.domain.lower()):
            continue
        if f.kind == "person" and not _tied_to_page(f, _squash(f.quote), _squash(pages[f.url])):
            continue
        out.append(f)
    return out


async def _model(ctx: MissionContext) -> BaseChatModel:
    return build_chat_model(await resolve(ctx.user_id, AgentRole.READER, ctx.keys))


class _Session:
    def __init__(self, ctx: MissionContext) -> None:
        self.ctx = ctx
        self.budget: RunBudget = ctx.budget or RunBudget()
        self.pages: dict[str, str] = {}
        # The addresses a search returned: the only ones a page may be read at.
        self.urls: set[str] = set()
        self.reported: list[dict[str, Any]] | None = None

    async def web_search(self, query: str) -> str:
        if not self.budget.spend("searches"):
            return SPENT
        found = await self.ctx.sourcing.web_search(query)
        if found.get("unavailable"):
            self.budget.web_failed += 1
            return "Live web search is not available right now. Use our own data."
        self.budget.web_ok += 1
        results = found.get("results", [])[:8]
        self.urls |= {r["url"] for r in results}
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

    async def report(self, findings: list[Any]) -> str:
        self.reported = [f.model_dump() if isinstance(f, BaseModel) else f for f in findings]
        return "Reported."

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
                "Finish: the findings, each with kind, name, quote, url, why and, for a "
                "company, domain and industry (its niche in a few words); for a person, "
                "org, org_domain and title.",
                _Report,
            ),
        ]


async def _loop(model: BaseChatModel, session: _Session, system: str, objective: str) -> None:
    tools = {t.name: t for t in session.tools()}
    bound = model.bind_tools(list(tools.values()))
    messages: list[BaseMessage] = [SystemMessage(system), HumanMessage(objective)]
    calls_left = LLMBudget(MAX_STEPS)
    while session.reported is None:
        try:
            calls_left.reserve()
        except BudgetExceeded:
            return
        reply = await bound.ainvoke(messages)
        messages.append(reply)
        if not getattr(reply, "tool_calls", None):
            return
        for call in reply.tool_calls:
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
            messages.append(ToolMessage(content=str(content), tool_call_id=call["id"]))


def _match(finding: Finding) -> dict[str, Any]:
    return {
        "domain": finding.domain,
        "matched_role_title": None,
        "matched_role_url": None,
        "fit_score": None,
        "fit_reasons": [finding.why or finding.quote][:1],
        "match_source": "agent_web",
    }


async def _save(ctx: MissionContext, kept: list[Finding]) -> dict[str, int]:
    journey = str(ctx.goal.get("journey") or "")
    goal_id = ctx.goal.get("id")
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
    companies = [f for f in kept if f.kind == "company" and f.domain]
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
        goal=json.dumps({k: ctx.goal.get(k) for k in ("journey", "title", "intent")})[:2000],
        profile=json.dumps({k: ctx.profile[k] for k in PROFILE_FIELDS if k in ctx.profile})[:1500],
    )
    await _loop(await _model(ctx), session, prompt.text, brief.objective)
    reported = session.reported or []
    kept = vet(ground(reported, session.pages), session.pages)
    dropped = len(reported) - len(kept)
    saved = await _save(ctx, kept) if kept else {"companies": 0, "people": 0}
    facts = sum(1 for f in kept if f.kind == "fact")
    return MissionResult(
        items=[f.model_dump(exclude_none=True) for f in kept],
        summary=(
            f"{len(kept)} grounded finding{'' if len(kept) == 1 else 's'}"
            + (f", {dropped} dropped as unverified" if dropped else "")
        ),
        sources=len(session.pages),
        extra={**saved, "facts": facts, "dropped": dropped, "objective": brief.objective},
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
