"""Benchmark the intake agent across Gemini models, on invented people.

Each person has an opening message and scripted answers for any follow-up (a slot
with no scripted answer gets "I am not sure"). The real agent runs the real loop;
nothing is stored. It calls the live model and spends tokens on the key you give it.

    cd inroad-agents
    INTAKE_BENCH_GEMINI_API_KEY=... PYTHONPATH=. .venv/bin/python evals/intake/bench.py \
        --models gemini-2.5-flash-lite,gemini-3.1-flash-lite --max-calls 800
    ... --only designer_student,gibberish      # a few people
    ... --parallel 3                           # people at once (default 3)
    ... --runs 3                               # each person three times

Per person: did it end on the right path (a confident or assumed ending on the wrong
path, or on a path for someone unclear, is the worst result), were the expected facts
in the card, did it finish within the expected number of questions, and how often it
had to use a plain template question because the model's own was missing or not
allowed. Reports go to evals/reports/ (git-ignored).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from app.agents.intake import agent, rules
from app.agents.intake.card import Card, Fact
from app.llm.registry import ModelChoice

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent / "reports"
NOT_SURE = "I am not sure"
MAX_TURNS = 6
TEMPLATE_TEXTS = {text for text, _ in rules.TEMPLATES.values()}


RETRYABLE = ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "504", "DEADLINE", "Timeout")
ATTEMPTS = 4


class Pacer:
    """Spaces model calls so a per-minute request cap on the key is not what is measured."""

    def __init__(self, rpm: float) -> None:
        self.gap = 60.0 / rpm
        self.next = 0.0
        self.lock = asyncio.Lock()

    async def wait(self) -> None:
        async with self.lock:
            now = time.monotonic()
            delay = max(0.0, self.next - now)
            self.next = max(now, self.next) + self.gap
        if delay:
            await asyncio.sleep(delay)


class Budget:
    def __init__(self, calls: int) -> None:
        self.left = calls

    def take(self) -> bool:
        if self.left <= 0:
            return False
        self.left -= 1
        return True


def _coverage(person: dict[str, Any], card: dict[str, Any]) -> float:
    wanted = person["slots"]
    if not wanted:
        return 1.0
    hit = 0
    for slot, words in wanted.items():
        found = card["slots"].get(slot)
        text = f"{found['value']} {found.get('quote', '')}".casefold() if found else ""
        hit += any(w.casefold() in text for w in words)
    return hit / len(wanted)


def _ending(person: dict[str, Any], out: dict[str, Any]) -> tuple[float, str]:
    expect, outcome = person["expect"], out["outcome"]
    if person["kind"] == "unclear":
        return (1.0, "ok") if outcome == "options" else (0.0, "overconfident_on_unclear")
    if outcome in ("confident", "assumed"):
        return (1.0, "ok") if out["journey"] == expect else (0.0, "wrong_confident")
    listed = {o["journey"] for o in out["options"]}
    return (0.5, "unsure_but_listed") if expect in listed else (0.0, "unsure_not_listed")


async def run_person(
    choice: ModelChoice, person: dict[str, Any], budget: Budget, pacer: Pacer
) -> dict[str, Any]:
    card = Card()
    facts = [Fact(**f) for f in person["facts"]]
    answer, question = person["opening"], ""
    latencies: list[float] = []
    templates = asked = dropped = 0
    out: dict[str, Any] = {}
    error = ""
    for _ in range(MAX_TURNS):
        if not budget.take():
            error = "budget_exhausted"
            break
        out = {}
        for attempt in range(ATTEMPTS):
            await pacer.wait()
            started = time.perf_counter()
            try:
                out = await agent.turn(
                    choice, card=card, answer=answer, question=question, facts=facts
                )
                latencies.append(time.perf_counter() - started)
                error = ""
                break
            except Exception as exc:  # noqa: BLE001 - a failing model is a result, not a crash
                error = f"{type(exc).__name__}: {str(exc)[:120]}"
                if not any(word in f"{type(exc).__name__} {exc}" for word in RETRYABLE):
                    break
                await asyncio.sleep(10 * (attempt + 1))
        if error:
            break
        dropped += out["dropped"]
        card = Card.model_validate(out["card"])
        if out["done"]:
            break
        asked += 1
        templates += out["question"]["text"] in TEMPLATE_TEXTS
        question = out["question"]["text"]
        answer = person["answers"].get(out["question"]["asks"], NOT_SURE)
    if error or not out.get("done"):
        return {"key": person["key"], "error": error or "never_finished", "latencies": latencies}
    end_score, end_flag = _ending(person, out)
    coverage = _coverage(person, out["card"])
    questions = len(out["card"]["asked"])
    excess = max(0, questions - person["max_questions"])
    efficiency = max(0.0, 1 - 0.25 * excess)
    template_rate = templates / asked if asked else 0.0
    score = 100 * (
        0.5 * end_score + 0.25 * coverage + 0.15 * efficiency + 0.10 * (1 - template_rate)
    )
    return {
        "key": person["key"],
        "kind": person["kind"],
        "score": round(score, 1),
        "flag": end_flag,
        "outcome": out["outcome"],
        "journey": out["journey"],
        "label": out["label"],
        "coverage": round(coverage, 2),
        "questions": questions,
        "template_rate": round(template_rate, 2),
        "dropped": dropped,
        "latencies": latencies,
    }


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def summarise(model: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    done = [r for r in rows if "score" in r]
    lat = [x for r in rows for x in r.get("latencies", [])]
    flags = [r["flag"] for r in done]
    return {
        "model": model,
        "people": len(rows),
        "errors": len(rows) - len(done),
        "mean_score": round(statistics.fmean(r["score"] for r in done), 1) if done else 0.0,
        "wrong_confident": flags.count("wrong_confident"),
        "overconfident_on_unclear": flags.count("overconfident_on_unclear"),
        "unsure_not_listed": flags.count("unsure_not_listed"),
        "coverage": round(statistics.fmean(r["coverage"] for r in done), 2) if done else 0.0,
        "mean_questions": round(statistics.fmean(r["questions"] for r in done), 2) if done else 0.0,
        "template_rate": round(statistics.fmean(r["template_rate"] for r in done), 2)
        if done
        else 0.0,
        "dropped_per_person": round(sum(r["dropped"] for r in done) / len(done), 2)
        if done
        else 0.0,
        "latency_p50_s": round(_pct(lat, 0.5), 2),
        "latency_p95_s": round(_pct(lat, 0.95), 2),
        "calls": len(lat),
    }


async def run_model(
    model: str, key: str, people: list[dict[str, Any]], parallel: int, budget: Budget, rpm: float
) -> list[dict[str, Any]]:
    choice = ModelChoice(provider="gemini", model=model, api_key=SecretStr(key), source="platform")
    gate = asyncio.Semaphore(parallel)
    pacer = Pacer(rpm)

    async def one(person: dict[str, Any]) -> dict[str, Any]:
        async with gate:
            return await run_person(choice, person, budget, pacer)

    return await asyncio.gather(*(one(p) for p in people))


def markdown(summaries: list[dict[str, Any]], runs: dict[str, list[dict[str, Any]]]) -> str:
    head = (
        "| model | score | wrong confident | overconfident on unclear | errors | coverage | "
        "questions | template rate | dropped/person | p50 s | p95 s | calls |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    lines = [
        f"| {s['model']} | {s['mean_score']} | {s['wrong_confident']} | "
        f"{s['overconfident_on_unclear']} | {s['errors']} | {s['coverage']} | "
        f"{s['mean_questions']} | "
        f"{s['template_rate']} | {s['dropped_per_person']} | {s['latency_p50_s']} | "
        f"{s['latency_p95_s']} | {s['calls']} |"
        for s in summaries
    ]
    misses = ["\n## People that did not score full marks, by model\n"]
    for model, rows in runs.items():
        bad = [r for r in rows if r.get("score", 0) < 90]
        misses.append(f"\n### {model}\n")
        for r in bad:
            what = (
                r.get("error")
                or f"{r['flag']} -> {r['outcome']} {r['journey']} {r['label']}".strip()
            )
            misses.append(f"- {r['key']}: {r.get('score', 0)} ({what})")
    return "# Intake benchmark\n\n" + head + "\n".join(lines) + "\n" + "\n".join(misses) + "\n"


async def main() -> None:
    import os

    parser = argparse.ArgumentParser()
    parser.add_argument("--models", required=True)
    parser.add_argument("--only", default="")
    parser.add_argument("--parallel", type=int, default=3)
    parser.add_argument("--max-calls", type=int, default=600)
    parser.add_argument("--rpm", type=float, default=8, help="model calls per minute, per model")
    parser.add_argument("--runs", type=int, default=1, help="times each person is run")
    args = parser.parse_args()
    key = os.environ.get("INTAKE_BENCH_GEMINI_API_KEY", "")
    if not key:
        raise SystemExit("Set INTAKE_BENCH_GEMINI_API_KEY.")

    people = json.loads((HERE / "personas.json").read_text())
    if args.only:
        wanted = set(args.only.split(","))
        people = [p for p in people if p["key"] in wanted]
    people = people * args.runs
    budget = Budget(args.max_calls)
    runs: dict[str, list[dict[str, Any]]] = {}
    for model in args.models.split(","):
        print(f"running {model} on {len(people)} people (calls left {budget.left})", flush=True)
        runs[model] = await run_model(model.strip(), key, people, args.parallel, budget, args.rpm)
        REPORTS.mkdir(exist_ok=True)
        (REPORTS / "intake-bench-partial.json").write_text(json.dumps(runs, indent=1))
    summaries = [summarise(m, rows) for m, rows in runs.items()]

    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M")
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"intake-bench-{stamp}.json").write_text(
        json.dumps({"summaries": summaries, "runs": runs}, indent=1)
    )
    report = markdown(summaries, runs)
    (REPORTS / f"intake-bench-{stamp}.md").write_text(report)
    print(report)


if __name__ == "__main__":
    asyncio.run(main())
