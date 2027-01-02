"""Scores finished Ask Introlee turns with the judge model you choose, and saves
the scores for the admin console's Evals tab. The console can start the same run
(app/observability/judging.py); by hand:

    uv run python -m evals.judge.run --dry-run
    uv run python -m evals.judge.run --provider openai --model gpt-6-luna

It reads the record in LangSmith, never in production, and sends each turn to the judge's provider
with the person's name, emails and phone numbers removed."""

from __future__ import annotations

import argparse
import asyncio
import logging
import time
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from app.core.settings import settings
from evals.judge import rubric
from evals.judge.cases import Turn, as_text, load
from evals.judge.model import (
    JudgeConfig,
    JudgeModel,
    JudgeNotReady,
    NoVerdict,
    ask,
    build,
    choose,
)
from evals.judge.providers import HOPELESS, why
from evals.record import Case, ScoresNotKept, save_run, target

KIND = "ask_judge"
AT_ONCE = 4
CHARS_PER_TOKEN = 4


@dataclass
class Outcome:
    cases: list[Case] = field(default_factory=list)
    # Turns the judge could not score. They are never counted as bad turns.
    unscored: list[tuple[uuid.UUID, str]] = field(default_factory=list)
    # Why, as codes (providers.why).
    reasons: Counter[str] = field(default_factory=Counter)
    tokens: Counter[str] = field(default_factory=Counter)


def _case(turn: Turn, verdict: rubric.Verdict | None) -> Case:
    checks: dict[str, Any] = verdict.model_dump() if verdict else {}
    if verdict:
        reason = verdict.summary
        if verdict.main_problem != "none":
            reason = f"{verdict.main_problem.replace('_', ' ')}: {reason}"
    else:
        reason = f"service error: the turn stopped before it had an answer ({turn.error})"
    return Case(
        # The same turn keeps its name, so two judges or two versions can be compared.
        name=f"{turn.asked[:80] or 'turn'} [{str(turn.job_id)[:8]}]",
        passed=rubric.passed(verdict) if verdict else False,
        reason=reason,
        score=rubric.score(verdict) if verdict else None,
        latency_ms=turn.latency_ms,
        got={"asked": turn.asked, "answer": turn.answer, "error": turn.error, **checks},
        user_id=turn.user_id,
        thread_id=turn.thread_id,
        job_ids=[str(turn.job_id)],
    )


# Told after each turn: the turn, its case (None when it could not be scored), and a line.
OnTurn = Callable[[Turn, Case | None, str], Awaitable[None]]


def _printer(total: int) -> OnTurn:
    began, done = time.perf_counter(), 0

    async def show(turn: Turn, case: Case | None, line: str) -> None:
        nonlocal done
        done += 1
        took = time.perf_counter() - began
        print(f"[{done}/{total}] {took:4.0f} s  {str(turn.job_id)[:8]}  {line}", flush=True)

    return show


async def judge_all(turns: list[Turn], model: Any, on_turn: OnTurn | None = None) -> Outcome:
    outcome, gate = Outcome(), asyncio.Semaphore(AT_ONCE)
    tell = on_turn or _printer(len(turns))

    async def one(turn: Turn) -> Case | None:
        if turn.messages is None:
            case = _case(turn, None)
            await tell(turn, case, "stopped with an error")
            return case
        async with gate:
            hopeless = next((r for r in HOPELESS if outcome.reasons[r]), None)
            if hopeless:
                outcome.unscored.append((turn.job_id, hopeless))
                outcome.reasons[hopeless] += 1
                await tell(turn, None, f"not scored: {hopeless}")
                return None
            try:
                verdict, used = await ask(model, rubric.SYSTEM, as_text(turn))
            except Exception as exc:  # noqa: BLE001 - one unscored turn must not lose the rest
                outcome.unscored.append((turn.job_id, type(exc).__name__))
                reason = "bad_answer" if isinstance(exc, NoVerdict) else why(exc)
                outcome.reasons[reason] += 1
                await tell(turn, None, f"not scored: {reason}")
                return None
        outcome.tokens.update(used)
        case = _case(turn, verdict)
        await tell(turn, case, f"score {case.score}")
        return case

    tasks = [asyncio.create_task(one(turn)) for turn in turns]
    try:
        outcome.cases = [c for c in await asyncio.gather(*tasks) if c is not None]
    finally:
        # Progress callbacks can fail while sibling turns are still using the provider.
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return outcome


def _report(outcome: Outcome) -> None:
    cases = outcome.cases
    for c in sorted(cases, key=lambda c: (c.passed, c.score or 0)):
        mark = "pass" if c.passed else "FAIL"
        print(f"{mark}  {c.score if c.score is not None else '-':>6}  {c.name}\n        {c.reason}")
    problems = Counter(c.got.get("main_problem", "service_error") for c in cases if not c.passed)
    print(f"\npassed {sum(c.passed for c in cases)} of {len(cases)}")
    if problems:
        print("problems:", ", ".join(f"{name} {n}" for name, n in problems.most_common()))
    if outcome.unscored:
        why = Counter(name for _, name in outcome.unscored)
        print(f"not scored: {len(outcome.unscored)} ({dict(why)}); these are not failures")
    print(f"judge tokens: {dict(outcome.tokens)}")


def save(
    outcome: Outcome,
    turns: list[Turn],
    judge: JudgeModel,
    started: datetime,
    batch_id: uuid.UUID | None = None,
) -> uuid.UUID:
    """`batch_id` joins the runs of several judges that were started together."""
    models = {t.model for t in turns if t.model}
    return save_run(
        kind=KIND,
        label=f"Ask Introlee turns, judged by {judge.name}",
        # `model` is the model that was scored, as in every other eval.
        model=models.pop() if len(models) == 1 else "mixed" if models else None,
        cases=outcome.cases,
        started_at=started,
        meta={
            "judge_provider": judge.provider,
            "judge_model": judge.name,
            "rubric": rubric.VERSION,
            "not_scored": len(outcome.unscored),
            "tokens": dict(outcome.tokens),
            "batch_id": str(batch_id) if batch_id else None,
        },
        # These are real people's threads: they must stay visible in the other views.
        mark=False,
    )


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score Ask Introlee turns with a second model.")
    parser.add_argument("--provider", help="openai, anthropic, gemini or qwen")
    parser.add_argument("--model", help="the judge model's name at that provider")
    parser.add_argument("--limit", type=int, default=20, help="newest turns to score")
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--thread", help="only this thread id")
    parser.add_argument("--dry-run", action="store_true", help="show what would be sent, send none")
    parser.add_argument("--no-save", action="store_true")
    return parser.parse_args()


async def main() -> None:
    args = _args()
    if settings.env == "production":
        raise SystemExit("the judge does not run in production: it sends people's chats out")
    try:
        # A dry run needs no model, so it can be read before one is chosen.
        judge = None if args.dry_run else choose(JudgeConfig(), args.provider, args.model)
        model = build(judge) if judge else None
        if judge and not args.no_save:
            target()  # fails here, before the judge costs anything, if scores cannot be saved
    except (JudgeNotReady, ScoresNotKept) as exc:
        raise SystemExit(str(exc)) from exc
    since = datetime.now(UTC) - timedelta(days=args.days)
    found = await load(since=since, limit=args.limit, thread_id=args.thread)
    turns = found.turns
    texts = [as_text(t) for t in turns if t.messages is not None]
    size = sum(len(rubric.SYSTEM) + len(t) for t in texts) // CHARS_PER_TOKEN
    print(f"{len(turns)} turns, {len(texts)} to judge, about {size:,} input tokens")
    if found.unnamed:
        print(f"left out {found.unnamed}: the person's name was not known, so not removed")
    if found.with_file:
        print(f"left out {found.with_file}: they used an attached file, which is not recorded")
    if judge is None:
        if texts:
            print(f"\nthe first one, as it would be sent:\n\n{texts[0]}")
        return
    if not turns:
        return
    if judge.name in {t.model for t in turns}:
        print("note: the judge is the same model as the agent, which tends to be too kind")
    started, began = datetime.now(UTC), time.perf_counter()
    outcome = await judge_all(turns, model)
    _report(outcome)
    print(f"took {time.perf_counter() - began:.0f} s")
    if texts and len(outcome.unscored) == len(texts):
        raise SystemExit("the judge scored nothing, so nothing was saved: check the model and key")
    if not args.no_save:
        run_id = save(outcome, turns, judge, started)
        print(f"saved for the admin console: eval run {run_id}")


if __name__ == "__main__":
    # The provider's own log line per request says nothing useful here.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    asyncio.run(main())
