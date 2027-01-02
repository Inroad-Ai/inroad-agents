"""Runs the Ask IntroLee judge (evals/judge) when an admin starts it in the console.

It runs inside this process, not as a queued job: the keys an admin gives for a run stay in
memory and are written nowhere. What is kept in Redis is progress only. If the process
stops, the run ends as "stopped" and can be started again."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from collections.abc import Awaitable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, cast, get_args

from pydantic import SecretStr
from redis.asyncio import Redis

from app.core.errors import AppError
from app.core.logging import exception_fields
from app.core.settings import settings
from app.observability import repository
from app.observability.schemas import (
    JudgeBatch,
    JudgeModelsRequest,
    JudgePick,
    JudgeProgress,
    JudgeProvider,
    JudgeProviderInfo,
    JudgeSetup,
    JudgeStart,
)
from evals.judge import run
from evals.judge.cases import Turn, load
from evals.judge.model import (
    JudgeConfig,
    JudgeModel,
    JudgeNotReady,
    NoJudgeKey,
    build,
    choose,
)
from evals.judge.providers import ModelsNotListed, list_models, why
from evals.record import Case

logger = logging.getLogger(__name__)

LABELS = {"openai": "OpenAI", "anthropic": "Anthropic (Claude)", "gemini": "Google Gemini"}
LABELS["qwen"] = "Qwen"
KEEP_SECONDS = 7 * 24 * 60 * 60
# One evaluation at a time. The lock is renewed while it runs, so it outlives a crash by
# no more than this.
RUNNING, LOCK_SECONDS, RENEW_SECONDS = "agents:judge-running", 60, 15
_RENEW = """
if redis.call('get', KEYS[1]) == ARGV[1] then
    return redis.call('expire', KEYS[1], ARGV[2])
end
return 0
"""
_RELEASE = """
if redis.call('get', KEYS[1]) == ARGV[1] then
    return redis.call('del', KEYS[1])
end
return 0
"""
# LangSmith shows a saved run a few seconds later; "done" waits for it, so its link opens.
SHOWN_TRIES, SHOWN_WAIT_SECONDS = 20, 2

_tasks: set[asyncio.Task[None]] = set()


@dataclass(frozen=True)
class _Judge:
    chosen: JudgeModel
    progress: JudgeProgress


def _key(batch_id: uuid.UUID) -> str:
    return f"agents:judge-batch:{batch_id}"


def _off() -> str | None:
    if settings.env == "production":
        return "production"  # it sends people's chats to a model provider
    return None if repository.active() else "recording_off"


def _choose(pick: JudgeModelsRequest, name: str) -> JudgeModel:
    given = pick.api_key.get_secret_value().strip() if pick.api_key else ""
    try:
        return choose(JudgeConfig(), pick.provider, name, SecretStr(given) if given else None)
    except NoJudgeKey:
        raise AppError(
            "judge_key_missing", f"Give an API key for {LABELS[pick.provider]}", status_code=422
        ) from None


def _saved_key(provider: JudgeProvider) -> bool:
    try:
        return bool(choose(JudgeConfig(), provider, "any"))
    except JudgeNotReady:
        return False


async def _running(redis: Redis) -> uuid.UUID | None:
    raw = await redis.get(RUNNING)
    return uuid.UUID(raw.decode() if isinstance(raw, bytes) else raw) if raw else None


async def setup(redis: Redis) -> JudgeSetup:
    config, reason = JudgeConfig(), _off()
    return JudgeSetup(
        available=reason is None,
        reason=cast(Any, reason),
        providers=[
            JudgeProviderInfo(
                id=name,
                label=LABELS[name],
                saved_key=_saved_key(name),
                default_model=config.judge_model or None
                if config.judge_provider.strip().lower() == name
                else None,
            )
            for name in get_args(JudgeProvider)
        ],
        running_batch=await _running(redis),
    )


async def models(asked: JudgeModelsRequest) -> list[str]:
    judge = _choose(asked, "any")
    try:
        return await list_models(judge.provider, judge.api_key.get_secret_value(), judge.base_url)
    except ModelsNotListed as exc:
        status = 502 if exc.reason == "models_unavailable" else 422
        raise AppError(
            f"judge_{exc.reason}", "The models could not be listed", status_code=status
        ) from None


def _judge(pick: JudgePick) -> _Judge:
    chosen = _choose(pick, pick.model)
    return _Judge(chosen, JudgeProgress(provider=pick.provider, model=pick.model))


async def start(redis: Redis, asked: JudgeStart) -> uuid.UUID:
    if _off():
        raise AppError("evaluation_off", "Evaluation is off here", status_code=409)
    judges = [_judge(pick) for pick in asked.judges]
    batch = JudgeBatch(
        id=uuid.uuid4(),
        limit=asked.limit,
        days=asked.days,
        started_at=datetime.now(UTC),
        judges=[j.progress for j in judges],
    )
    if not await redis.set(RUNNING, str(batch.id), nx=True, ex=LOCK_SECONDS):
        raise AppError("evaluation_running", "An evaluation is already running", status_code=409)
    try:
        await _write(redis, batch)
    except BaseException:
        await cast(Awaitable[int], redis.eval(_RELEASE, 1, RUNNING, str(batch.id)))
        raise
    entered = asyncio.Event()
    task = asyncio.create_task(_run(redis, batch, judges, entered))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    # Shutdown must be able to run the task's cleanup even immediately after start.
    await entered.wait()
    return batch.id


async def stop() -> None:
    """The process is going down: each run ends, and says so."""
    for task in list(_tasks):
        task.cancel()
    await asyncio.gather(*_tasks, return_exceptions=True)


async def read(redis: Redis, batch_id: uuid.UUID) -> JudgeBatch | None:
    raw = await redis.get(_key(batch_id))
    if raw is None:
        return None
    batch = JudgeBatch.model_validate_json(raw)
    if batch.status == "running" and await _running(redis) != batch_id:
        # It may have finished between the two reads.
        batch = JudgeBatch.model_validate_json(await redis.get(_key(batch_id)) or raw)
        if batch.status == "running":
            _end(batch, "stopped")
    return batch


async def _write(redis: Redis, batch: JudgeBatch) -> None:
    await redis.set(_key(batch.id), batch.model_dump_json(), ex=KEEP_SECONDS)


def _end(batch: JudgeBatch, error: str | None = None) -> None:
    for judge in batch.judges:
        if judge.status in ("waiting", "running"):
            judge.status, judge.error = "failed", error
    worked = any(j.status == "done" for j in batch.judges)
    batch.status, batch.error = "done" if worked else "failed", error
    batch.ended_at = datetime.now(UTC)


async def _run(
    redis: Redis, batch: JudgeBatch, judges: list[_Judge], entered: asyncio.Event
) -> None:
    renew = asyncio.create_task(_keep_lock(redis, batch.id))
    work = asyncio.create_task(_evaluate(redis, batch, judges))
    error: str | None = "stopped"
    try:
        entered.set()
        done, _ = await asyncio.wait((work, renew), return_when=asyncio.FIRST_COMPLETED)
        if work in done:
            error = await work
            if renew in done:
                await renew
        else:
            # A lost lease must stop this batch before another one does more work.
            await renew
    except repository.RecordUnavailable:
        error = "record_unavailable"
    except Exception as exc:  # noqa: BLE001 - the admin is told, and the log says where
        logger.error("judge.failed", extra={"extra_fields": exception_fields(exc)})
    finally:
        renew.cancel()
        work.cancel()
        await asyncio.gather(renew, work, return_exceptions=True)
        try:
            _end(batch, error)
            await _write(redis, batch)
        finally:
            await cast(Awaitable[int], redis.eval(_RELEASE, 1, RUNNING, str(batch.id)))


async def _keep_lock(redis: Redis, batch_id: uuid.UUID) -> None:
    while True:
        await asyncio.sleep(RENEW_SECONDS)
        renewed = await cast(
            Awaitable[int], redis.eval(_RENEW, 1, RUNNING, str(batch_id), str(LOCK_SECONDS))
        )
        if not renewed:
            return


async def _evaluate(redis: Redis, batch: JudgeBatch, judges: list[_Judge]) -> str | None:
    since = batch.started_at - timedelta(days=batch.days)
    found = await load(since=since, limit=batch.limit, thread_id=None)
    batch.turns, batch.left_out = len(found.turns), found.unnamed + found.with_file
    if not found.turns:
        return "no_turns"
    await _write(redis, batch)
    # Every model scores the same turns, so their scores can be compared.
    tasks = [asyncio.create_task(_score(redis, batch, judge, found.turns)) for judge in judges]
    try:
        await asyncio.gather(*tasks)
    finally:
        # A progress-store failure must stop every judge before the lease is released.
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return None


async def _score(redis: Redis, batch: JudgeBatch, judge: _Judge, turns: list[Turn]) -> None:
    try:
        await _score_turns(redis, batch, judge, turns)
    except Exception as exc:  # noqa: BLE001 - one model must not end its siblings' work
        logger.error("judge.model_failed", extra={"extra_fields": exception_fields(exc)})
        judge.progress.status, judge.progress.error = "failed", why(exc)
        await _write(redis, batch)


async def _score_turns(redis: Redis, batch: JudgeBatch, judge: _Judge, turns: list[Turn]) -> None:
    progress = judge.progress
    progress.status = "running"

    async def on_turn(turn: Turn, case: Case | None, line: str) -> None:
        if case is None:
            progress.not_scored += 1
        else:
            progress.scored += 1
            progress.passed += case.passed
        await _write(redis, batch)

    started = datetime.now(UTC)
    # Off the event loop: the first use of a provider loads its package, which takes seconds.
    model = await asyncio.to_thread(build, judge.chosen)
    outcome = await run.judge_all(turns, model, on_turn)
    if outcome.unscored:
        progress.error = outcome.reasons.most_common(1)[0][0]
    if len(outcome.unscored) == sum(t.messages is not None for t in turns) and outcome.unscored:
        progress.status = "failed"  # nothing was judged, so there is nothing to save
    else:
        try:
            progress.run_id = await asyncio.to_thread(
                run.save, outcome, turns, judge.chosen, started, batch.id
            )
        except Exception as exc:  # noqa: BLE001 - another model's scores must still be kept
            logger.error("judge.not_saved", extra={"extra_fields": exception_fields(exc)})
            progress.status, progress.error = "failed", "not_saved"
        else:
            try:
                await _wait_until_shown(progress.run_id, len(outcome.cases))
                progress.status = "done"
            except (repository.RecordUnavailable, TimeoutError):
                # Saving succeeded: keep its link and distinguish a read failure.
                progress.status, progress.error = "failed", "record_unavailable"
    await _write(redis, batch)


async def _wait_until_shown(run_id: uuid.UUID, cases: int) -> None:
    for _ in range(SHOWN_TRIES):
        with contextlib.suppress(repository.RecordUnavailable):
            if (
                await repository.get_eval_run(run_id)
                and len(await repository.eval_results(run_id)) >= cases
            ):
                return
        await asyncio.sleep(SHOWN_WAIT_SECONDS)
    raise TimeoutError("Evaluation scores are not readable yet")
