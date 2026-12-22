"""A draft run inroad-api handed over (the Write button, the nightly routine,
a day's drafts): the writer writes it, then the run is finished with what
happened. A failure of ours sends it back to inroad-api's writer."""

from __future__ import annotations

import uuid

import pytest

from app.agents.outreach_writer.agent import Written
from app.connectors.inroad_api.tools import DraftRefused, NotSupported
from app.outreach import service


class _Api:
    def __init__(self) -> None:
        self.finished: list[tuple[str, str | None]] = []

    async def finish_run(self, run_id, user_id, status, error_code=None):
        self.finished.append((status, error_code))


def _write(outcome):
    async def write(user_id, goal_id, person_id, **kwargs):
        write.kwargs = kwargs
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return write


RUN = {
    "user_id": uuid.uuid4(),
    "goal_id": "goal",
    "person_id": "person",
    "sequence_index": 1,
    "angle": "a talk",
    "hold": True,
}


@pytest.mark.parametrize(
    "outcome, finished",
    [
        (Written("s", "b", "manual"), ("completed", None)),
        (DraftRefused("person_context_missing", "x"), ("failed", "person_context_missing")),
        (NotSupported("brief"), ("failed", "writer_failed")),
        (RuntimeError("model down"), ("failed", "writer_failed")),
    ],
)
async def test_the_run_ends_with_what_happened(outcome, finished):
    api, write = _Api(), _write(outcome)

    await service.draft(api, write, run_id=uuid.uuid4(), **RUN)

    assert api.finished == [finished]
    assert (write.kwargs["sequence_index"], write.kwargs["angle"], write.kwargs["hold"]) == (
        1,
        "a talk",
        True,
    )
