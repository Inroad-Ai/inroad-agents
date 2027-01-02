"""What the code running right now belongs to: the job, the current step, and
the person. Kept in context variables, so call sites need no new arguments and
parallel children (asyncio.gather copies the context) never mix."""

from __future__ import annotations

import uuid
from collections import OrderedDict
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

from app.observability.config import config

if TYPE_CHECKING:
    # Type only: the loader imports this module to remember each prompt.
    from app.prompts.loader import Prompt


@dataclass
class Job:
    id: uuid.UUID
    kind: str
    user_id: uuid.UUID | None
    thread_kind: str | None = None
    thread_id: str | None = None
    plan_id: uuid.UUID | None = None
    turn_id: str | None = None
    journey: str | None = None
    parent_thread_id: str | None = None
    user_name: str | None = None
    user_email: str | None = None
    goal_id: uuid.UUID | None = None
    goal_title: str | None = None
    # Set when the job reported an error to the person without raising.
    error: str | None = None


@dataclass(frozen=True)
class StepRef:
    id: uuid.UUID
    name: str
    mission_id: str | None = None


current_job: ContextVar[Job | None] = ContextVar("observability_job", default=None)
current_step: ContextVar[StepRef | None] = ContextVar("observability_step", default=None)


def annotate_job(
    *,
    journey: str | None = None,
    plan_id: uuid.UUID | None = None,
    goal_id: uuid.UUID | None = None,
    goal_title: str | None = None,
) -> None:
    """Facts a job learns after it starts, such as the goal and its journey."""
    job = current_job.get()
    if job is None:
        return
    if journey:
        job.journey = journey
    if plan_id:
        job.plan_id = plan_id
    if goal_id:
        job.goal_id = goal_id
    if goal_title:
        job.goal_title = goal_title[:300]


def chat_thread() -> str | None:
    """The chat thread the running job belongs to, so work it starts (a goal
    run) can point back to the chat that asked for it."""
    job = current_job.get()
    return job.thread_id if job is not None and job.thread_kind == "chat" else None


def mark_job_error(code: str) -> None:
    """The job told the person something went wrong; it ends as failed."""
    job = current_job.get()
    if job is not None:
        job.error = code


_IDENTITY_LIMIT = 10_000
_identities: OrderedDict[uuid.UUID, tuple[str | None, str | None]] = OrderedDict()


def remember_identity(user_id: uuid.UUID, user: object) -> None:
    """Name and email from the user context inroad-api sends (`user` block). An account
    with no name is remembered too: that is not the same as never looked up."""
    if not config.langsmith_enabled or not isinstance(user, dict):
        return
    name, email = user.get("name"), user.get("email")
    identity = (
        name if isinstance(name, str) and name else None,
        email if isinstance(email, str) and email else None,
    )
    if identity == (None, None) and "name" not in user:
        return  # the block told us nothing
    _identities[user_id] = identity
    _identities.move_to_end(user_id)
    while len(_identities) > _IDENTITY_LIMIT:
        _identities.popitem(last=False)
    job = current_job.get()
    if job is not None and job.user_id == user_id:
        job.user_name, job.user_email = identity


def identity_known(user_id: uuid.UUID) -> bool:
    return user_id in _identities


def identity_of(user_id: uuid.UUID | None) -> tuple[str | None, str | None]:
    if user_id is None:
        return None, None
    return _identities.get(user_id, (None, None))


_PROMPT_LIMIT = 256
_prompts: OrderedDict[str, tuple[str, str]] = OrderedDict()


def remember_prompt(prompt: Prompt) -> None:
    """Prompts loaded lately, so a model call can be matched to its prompt by
    text without any change at the call site. They hold people's data, so none is kept
    while recording is off."""
    if not config.langsmith_enabled:
        return
    _prompts[prompt.text] = (prompt.name, prompt.version)
    _prompts.move_to_end(prompt.text)
    while len(_prompts) > _PROMPT_LIMIT:
        _prompts.popitem(last=False)


def prompt_of(texts: list[str]) -> tuple[str | None, str | None]:
    for text in texts:
        for prompt_text, found in reversed(_prompts.items()):
            if prompt_text and text.startswith(prompt_text):
                return found
    return None, None
