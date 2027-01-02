"""Eval runs: saved by evals/record.py, read back through /v1/observability/evals,
and left out of the other admin views."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from app.observability import repository
from app.observability.evals import change
from app.observability.recorder import JobSpec, job, step
from app.observability.schemas import EvalCase
from app.observability.writer import writer
from evals.record import Case, save_run
from tests.observability.conftest import READ
from tests.observability.fake_langsmith import FakeLangSmith
from tests.observability.test_routes import _model, _reply


async def _person_job(user_id: uuid.UUID) -> None:
    spec = JobSpec(user_id=user_id, thread_kind="chat", thread_id="t1")
    async with job("chat_turn", spec), step("agent", "concierge"):
        await _model(_reply("Done.", 50, 10)).ainvoke("hi")


def _save(kind: str, cases: list[Case], ago_minutes: int = 0) -> uuid.UUID:
    return save_run(
        kind=kind,
        label=f"{kind} run",
        provider="gemini",
        model="gemini-test",
        started_at=datetime.now(UTC) - timedelta(minutes=ago_minutes),
        cases=cases,
    )


async def test_a_run_is_saved_with_its_cases_and_marks_its_jobs(langsmith: FakeLangSmith) -> None:
    person = uuid.uuid4()
    await _person_job(person)
    await writer.flush()
    run_id = _save(
        "live_scenarios",
        [
            Case(name="backend", passed=True, latency_ms=1000, user_id=person),
            Case(name="founder", passed=False, reason="plan failed", latency_ms=3000),
        ],
    )

    run = await repository.get_eval_run(run_id)
    assert run is not None
    assert (run.cases, run.passed, run.failed) == (2, 1, 1)
    assert (run.avg_latency_ms, run.slowest_latency_ms) == (2000, 3000)
    results = await repository.eval_results(run_id)
    assert [r.case for r in results] == ["founder", "backend"]  # failed first
    assert run.made_users == [str(person)]
    # Feedback makes LangSmith keep the scores for 180 days instead of 14.
    assert {f["run_id"] for f in langsmith.feedback} >= {str(run_id)}
    assert len(langsmith.feedback) == 3


async def test_eval_traffic_is_left_out_of_the_other_views(
    api_client: Any, langsmith: FakeLangSmith
) -> None:
    real, tester = uuid.uuid4(), uuid.uuid4()
    await _person_job(real)
    await _person_job(tester)
    await writer.flush()
    _save("live_scenarios", [Case(name="a", passed=True, user_id=tester)])

    people = (await api_client.get("/v1/observability/people", headers=READ)).json()["items"]
    ids = {p["user_id"] for p in people}
    assert str(real) in ids and str(tester) not in ids
    with_evals = (
        await api_client.get("/v1/observability/people?include_evals=true", headers=READ)
    ).json()["items"]
    assert str(tester) in {p["user_id"] for p in with_evals}

    runs = (await api_client.get("/v1/observability/runs", headers=READ)).json()["items"]
    assert str(tester) not in {r["user_id"] for r in runs}
    # Opening that person directly still shows their jobs.
    theirs = (
        await api_client.get(f"/v1/observability/runs?user_id={tester}", headers=READ)
    ).json()["items"]
    assert theirs

    usage = (await api_client.get("/v1/observability/usage?group_by=kind", headers=READ)).json()[
        "rows"
    ]
    all_usage = (
        await api_client.get(
            "/v1/observability/usage?group_by=kind&include_evals=true", headers=READ
        )
    ).json()["rows"]
    assert sum(r["calls"] for r in all_usage) == sum(r["calls"] for r in usage) + 1


async def test_runs_detail_compare_and_trend_routes(
    api_client: Any, langsmith: FakeLangSmith
) -> None:
    base = _save(
        "intake_bench",
        [
            Case(name="kept", passed=True, score=95),
            Case(name="broke", passed=True, score=92),
            Case(name="gone", passed=True),
        ],
        ago_minutes=10,
    )
    job_id = str(uuid.uuid4())
    target = _save(
        "intake_bench",
        [
            Case(name="kept", passed=True, score=96),
            Case(name="broke", passed=False, score=40, reason="wrong_confident"),
            Case(name="added", passed=True, job_ids=[job_id], thread_id="eval:intake:x"),
        ],
    )

    page = (await api_client.get("/v1/observability/evals/runs", headers=READ)).json()
    ours = [r for r in page["items"] if r["id"] in (str(base), str(target))]
    assert [r["id"] for r in ours] == [str(target), str(base)]  # newest first
    assert ours[0]["pass_rate"] == round(2 / 3, 4)
    assert "intake_bench" in page["kinds"]
    filtered = (
        await api_client.get("/v1/observability/evals/runs?kind=planner", headers=READ)
    ).json()["items"]
    assert str(target) not in {r["id"] for r in filtered}

    detail = (await api_client.get(f"/v1/observability/evals/runs/{target}", headers=READ)).json()
    assert detail["run"]["model"] == "gemini-test"
    assert detail["cases"][0]["case"] == "broke"
    added = next(c for c in detail["cases"] if c["case"] == "added")
    assert (added["job_id"], added["thread_id"]) == (job_id, "eval:intake:x")

    compared = (
        await api_client.get(
            f"/v1/observability/evals/compare?base={base}&target={target}", headers=READ
        )
    ).json()
    assert (compared["worse"], compared["better"], compared["same"]) == (1, 0, 1)
    assert (compared["new"], compared["missing"]) == (1, 1)
    assert [c["change"] for c in compared["cases"]] == ["worse", "new", "missing", "same"]

    points = (
        await api_client.get("/v1/observability/evals/trend?kind=intake_bench", headers=READ)
    ).json()["points"]
    mine = [p["id"] for p in points if p["id"] in (str(base), str(target))]
    assert mine == [str(base), str(target)]  # oldest first

    missing = uuid.uuid4()
    assert (
        await api_client.get(f"/v1/observability/evals/runs/{missing}", headers=READ)
    ).status_code == 404
    assert (
        await api_client.get(
            f"/v1/observability/evals/compare?base={base}&target={missing}", headers=READ
        )
    ).status_code == 404


async def test_eval_routes_need_the_observability_scope(api_client: Any) -> None:
    assert (await api_client.get("/v1/observability/evals/runs")).status_code in (401, 403)


def _case(passed: bool, score: float | None = None) -> EvalCase:
    return EvalCase(
        case="c",
        passed=passed,
        score=Decimal(str(score)) if score is not None else None,
        reason=None,
        latency_ms=None,
        user_id=None,
        thread_id=None,
        job_id=None,
    )


def test_a_case_changes_by_pass_first_then_by_a_clear_score_move() -> None:
    assert change(_case(True), _case(False)) == "worse"
    assert change(_case(False), _case(True)) == "better"
    assert change(_case(True, 80), _case(True, 70)) == "worse"
    assert change(_case(True, 80), _case(True, 83)) == "same"
    assert change(_case(False, 10), _case(False, 30)) == "better"
    assert change(None, _case(True)) == "new"
    assert change(_case(True), None) == "missing"


async def test_erasing_a_person_removes_only_their_record(langsmith: FakeLangSmith) -> None:
    person, other = uuid.uuid4(), uuid.uuid4()
    await _person_job(person)
    await _person_job(other)
    await writer.flush()
    cases = [Case(name=str(u), passed=True, user_id=u, got="chat") for u in (person, other)]
    run_id = _save("live_scenarios", cases)
    await repository.delete_for_user(person)
    assert [c.user_id for c in await repository.eval_results(run_id)] == [other]
    owners = {langsmith.of(r).get("user_id") for r in langsmith.stored.values()}
    assert owners == {str(other), None}


async def test_a_judged_turn_is_scored_in_langsmith_and_stays_visible(
    api_client: Any, langsmith: FakeLangSmith
) -> None:
    person = uuid.uuid4()
    await _person_job(person)
    await writer.flush()
    (root,) = [r for r in langsmith.stored.values() if r["name"] == "chat_turn"]
    case = Case(name="t", passed=False, score=40, user_id=person, job_ids=[str(root["id"])])
    save_run(kind="ask_judge", cases=[case], started_at=datetime.now(UTC), mark=False)
    score = langsmith.feedback[-1]
    assert (score["run_id"], score["key"], score["score"]) == (str(root["id"]), "ask_judge", 40)
    assert score["extend_trace_retention"] is False
    people = (await api_client.get("/v1/observability/people", headers=READ)).json()["items"]
    assert [p["user_id"] for p in people] == [str(person)]
