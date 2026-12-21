"""Recommending a journey for a goal sentence: the model reads it and says
which path fits and why, or says it needs more detail. A journey outside the
four, or an answer without a reason, is never passed on."""

from __future__ import annotations

import uuid
from typing import Any

from app.agents.journey_recommender import agent as recommender
from app.agents.journey_recommender.agent import Recommendation


def _model(monkeypatch, answer: Recommendation | Exception) -> list[str]:
    asked: list[str] = []

    class _Runnable:
        async def ainvoke(self, prompt: str) -> Recommendation:
            asked.append(prompt)
            if isinstance(answer, Exception):
                raise answer
            return answer

    monkeypatch.setattr(recommender, "structured", lambda choice, schema: _Runnable())
    return asked


async def test_a_clear_sentence_gets_a_journey_and_a_reason(monkeypatch):
    asked = _model(
        monkeypatch,
        Recommendation(journey="founder", clear=True, reason="You sell a product and want buyers."),
    )

    found = await recommender.recommend(object(), "find clinics that would buy my booking app")

    assert found == {
        "journey": "founder",
        "clear": True,
        "reason": "You sell a product and want buyers.",
    }
    assert "find clinics that would buy my booking app" in asked[0]


async def test_an_unclear_sentence_asks_for_more_and_names_no_journey(monkeypatch):
    _model(monkeypatch, Recommendation(journey="job_seeker", clear=False, reason="asdf"))

    found = await recommender.recommend(object(), "asdf")

    assert found["clear"] is False and found["journey"] is None
    assert "more" in found["reason"].lower()


async def test_the_route_recommends_for_a_person_and_a_failing_model_says_so(
    api_client, monkeypatch
):
    from app.conversations import router as _  # noqa: F401 - app wiring
    from app.journey_recommendation import router as route

    async def resolve(*args: Any, **kwargs: Any) -> object:
        return object()

    async def fake(choice: object, goal: str, **kwargs: Any) -> dict[str, Any]:
        return {"journey": "job_seeker", "clear": True, "reason": "You want a role."}

    class _Tools:
        keys = None

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(route, "build_tools", lambda capability: _Tools())
    monkeypatch.setattr(route, "resolve", resolve)
    monkeypatch.setattr(route.recommender, "recommend", fake)
    body = {"user_id": str(uuid.uuid4()), "goal": "a backend role in Lahore", "capability": "c"}

    ok = await api_client.post("/v1/journey-recommendation", json=body)
    assert ok.status_code == 200 and ok.json()["journey"] == "job_seeker"

    async def broken(choice: object, goal: str, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("model down")

    monkeypatch.setattr(route.recommender, "recommend", broken)
    down = await api_client.post("/v1/journey-recommendation", json=body)
    assert down.status_code == 503
    empty = {"user_id": body["user_id"], "goal": " ", "capability": "c"}
    assert (await api_client.post("/v1/journey-recommendation", json=empty)).status_code == 422


async def test_what_onboarding_collected_goes_to_the_model_with_both_answers(monkeypatch):
    asked = _model(
        monkeypatch,
        Recommendation(journey="founder", clear=True, reason="You run a clinic booking app."),
    )

    found = await recommender.recommend(
        object(),
        "",
        about="I run a booking app for clinics",
        facts={"Role": "Founder", "Company": "Bookly"},
    )

    assert found["journey"] == "founder"
    prompt = asked[0]
    assert "I run a booking app for clinics" in prompt and "Bookly" in prompt


async def test_a_goal_that_fits_none_of_the_four_gets_its_own_named_path(monkeypatch):
    _model(
        monkeypatch,
        Recommendation(
            journey="general",
            clear=True,
            reason="You want design clients for your freelance work.",
            label="Freelance clients",
        ),
    )

    found = await recommender.recommend(object(), "find clients for my freelance design work")

    assert found == {
        "journey": "general",
        "clear": True,
        "reason": "You want design clients for your freelance work.",
        "label": "Freelance clients",
    }


async def test_a_general_path_without_a_name_is_called_something_else(monkeypatch):
    _model(monkeypatch, Recommendation(journey="general", clear=True, reason="You want something."))

    found = await recommender.recommend(object(), "something unusual")

    assert found["label"] == "Something else"


async def test_what_the_model_understood_comes_back_so_the_person_types_less(monkeypatch):
    _model(
        monkeypatch,
        Recommendation(
            journey="meet_people",
            clear=True,
            reason="You want mentors.",
            label="ignored for a named path",
            who="Climate founders",
            where="Berlin",
            industry="  ",
            roles=["Founder", "CEO"],
        ),
    )

    found = await recommender.recommend(object(), "I want to meet climate founders in Berlin")

    assert "label" not in found
    assert found["details"] == {
        "who": "Climate founders",
        "where": "Berlin",
        "roles": ["Founder", "CEO"],
    }
