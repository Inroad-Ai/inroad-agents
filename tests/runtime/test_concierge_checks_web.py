"""Our own data being empty is not the same as there being none: Ask looks on the live web
before it tells the person nothing was found."""

import json
import uuid
from typing import Any

import pytest

from app.agents.concierge.tools import TurnDeps, build_tools
from app.context.builder import ContextPack
from app.prompts.loader import load_prompt
from app.streaming.emitter import Emitter

ELSEWHERE = {
    "domain": "abroad.example",
    "title": "Backend Engineer",
    "source_url": "https://abroad.example/job",
    "locations": ["Remote, United States"],
    "workplace_type": "remote",
    "country": "US",
}
LOOKUPS = [
    ("search_jobs", {"role": "nurse"}),
    ("search_companies", {"query": "hospital"}),
    ("get_company", {"domain": "harbour.example"}),
]


class _Sourcing:
    def __init__(self, held: list[dict[str, Any]], web_down: bool = False) -> None:
        self.held = held
        self.web_down = web_down

    async def search_jobs(self, **_: Any) -> list[dict[str, Any]]:
        return self.held

    async def search_companies(self, **_: Any) -> list[dict[str, Any]]:
        return self.held

    async def company(self, domain: str) -> dict[str, Any] | None:
        return self.held[0] if self.held else None

    async def web_search(self, query: str) -> dict[str, Any]:
        return {"results": [], "unavailable": self.web_down}


class _Tools:
    def __init__(self, sourcing: _Sourcing) -> None:
        self.sourcing = sourcing


@pytest.fixture
def tools_for(db_session, redis, log):
    def build(sourcing: _Sourcing) -> dict[str, Any]:
        user = uuid.uuid4()
        profile = {"location": "Lahore, Pakistan", "country": "PK", "work_preference": ["remote"]}
        deps = TurnDeps(
            user_id=user,
            db=db_session,
            redis=redis,
            tools=_Tools(sourcing),  # type: ignore[arg-type]
            pack=ContextPack(user_id=user, profile=profile, goals=[], saved_domains=frozenset()),
            emitter=Emitter(log, "turn:w1"),
        )
        return {t.name: t for t in build_tools(deps)}

    return build


@pytest.mark.parametrize(("name", "args"), LOOKUPS)
async def test_an_empty_lookup_sends_ask_to_the_web(tools_for, name, args):
    assert "web_search" in await tools_for(_Sourcing([]))[name].ainvoke(args)


async def test_roles_that_were_all_left_out_send_ask_to_the_web(tools_for):
    out = await tools_for(_Sourcing([ELSEWHERE]))["search_jobs"].ainvoke({"role": "backend"})

    assert json.loads(out)["left_out"] == 1 and "web_search" in out


@pytest.mark.parametrize(("name", "args"), LOOKUPS[1:])
async def test_a_lookup_that_found_something_does_not(tools_for, name, args):
    held = {"domain": "harbour.example", "name": "Harbour Hospital"}

    assert "web_search" not in await tools_for(_Sourcing([held]))[name].ainvoke(args)


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("search_companies", {"query": "clinic", "country": "PK"}),
        ("search_jobs", {"role": "backend", "country": "PK"}),
    ],
)
async def test_results_from_another_country_are_not_what_was_asked_for(tools_for, name, args):
    """Dropping a filter finds something, but not the thing they asked about."""

    class OnlyElsewhere(_Sourcing):
        async def search_jobs(self, country: str | None = None, **_: Any) -> list[dict[str, Any]]:
            return [] if country else self.held

        search_companies = search_jobs

    held = {**ELSEWHERE, "locations": ["Remote, Worldwide"], "name": "Abroad"}
    out = json.loads(await tools_for(OnlyElsewhere([held]))[name].ainvoke(args))

    assert out["widened"] == ["country"] and "web_search" in out["next"]


@pytest.mark.parametrize("web_down", [False, True])
async def test_once_the_web_was_tried_an_empty_lookup_is_the_answer(tools_for, web_down):
    tools = tools_for(_Sourcing([], web_down))
    await tools["web_search"].ainvoke({"query": "nurse jobs"})

    assert "web_search" not in await tools["search_jobs"].ainvoke({"role": "nurse"})


def test_the_prompt_asks_for_the_web_before_saying_none():
    text = load_prompt(
        "concierge",
        **dict.fromkeys(
            [
                "today",
                "focus",
                "goals",
                "profile",
                "readiness",
                "facts",
                "saved",
                "episodes",
                "viewing",
                "files",
            ],
            "",
        ),
        earlier="",
    ).text

    assert "Never say there is none" in text and "At most three searches per answer" not in text
