"""Tailoring runs in the worker; its status and result wait in Redis for a
day, readable only by the person it is for."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from redis.asyncio import Redis

from app.agents.resume_tailor import agent as resume_tailor
from app.core.logging import exception_fields
from app.core.steps import StepLog, counted
from app.observability.context import mark_job_error

logger = logging.getLogger(__name__)

TTL_SECONDS = 24 * 3600
Writer = Callable[[dict[str, Any]], Awaitable[Any]]


def _key(job_id: str) -> str:
    return f"agents:tailor:{job_id}"


async def _set(redis: Redis, job_id: str, user_id: uuid.UUID, **fields: Any) -> None:
    if fields.get("status") == "failed":
        # Shown as a failed run in the admin panel (app/observability), not only here.
        mark_job_error(str(fields.get("error") or "failed"))
    await redis.set(_key(job_id), json.dumps({"user_id": str(user_id), **fields}), ex=TTL_SECONDS)


async def queued(redis: Redis, *, job_id: str, user_id: uuid.UUID) -> None:
    await _set(redis, job_id, user_id, status="running")


async def read(redis: Redis, *, job_id: str, user_id: uuid.UUID) -> dict[str, Any] | None:
    raw = await redis.get(_key(job_id))
    if raw is None:
        return None
    data: dict[str, Any] = json.loads(raw)
    if data.pop("user_id") != str(user_id):
        return None
    return data


async def run(
    redis: Redis,
    api: Any,
    write: Writer,
    *,
    job_id: str,
    user_id: uuid.UUID,
    goal_id: uuid.UUID,
    company_id: uuid.UUID,
    role: str | None,
) -> None:
    async def show(steps: list[dict[str, Any]]) -> None:
        await _set(redis, job_id, user_id, status="running", steps=steps)

    log = StepLog(show)
    try:
        async with log.step("Reading the role") as step:
            data = await api.tailor_input(user_id, goal_id, company_id, role)
            company = (data.get("company") or {}).get("name") or "the company"
            listed = counted(len(data["role"].get("skills") or []), "skill")
            step.detail = (
                f"{data['role']['title'] or 'Their open role'} at {company}, {listed} listed"
            )
        async with log.step("Reading your resume") as step:
            resume = data.get("resume") or {}
            step.detail = (
                f"{counted(len(resume.get('work_history') or []), 'role')}, "
                f"{counted(len(resume.get('skills') or []), 'skill')}"
            )
        async with log.step("Matching each requirement to your experience") as step:
            found = await write(data)
            step.detail = counted(len(found.requirements), "requirement") + " checked"
        async with log.step("Checking every edit against your resume") as step:
            # Grounded here too, so nothing reaches the person that is not on the resume.
            kept = resume_tailor.ground(found, data)
            dropped = len(found.changes) - len(kept.changes)
            step.detail = f"kept {len(kept.changes)} of {counted(len(found.changes), 'edit')}"
            if dropped:
                step.detail += (
                    ": the other is not on your resume"
                    if dropped == 1
                    else f": {dropped} others are not on your resume"
                )
        result = {
            "role": data["role"]["title"],
            "roles": data.get("roles", []),
            "url": data["role"].get("url"),
            **kept.model_dump(),
        }
        await _set(redis, job_id, user_id, status="done", result=result, steps=log.steps)
    except Exception as exc:  # noqa: BLE001 - the person sees a plain failure, not the cause
        logger.warning("tailor.failed", extra={"extra_fields": exception_fields(exc)})
        code = "no_resume" if getattr(exc, "status", None) == 409 else "tailor_failed"
        await _set(redis, job_id, user_id, status="failed", error=code, steps=log.steps)
