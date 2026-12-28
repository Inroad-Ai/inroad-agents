"""The Outreach Writer: it reads what a message may be written from, writes,
submits, and writes again with the reason when inroad-api refuses it."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from pydantic import BaseModel

from app.agents.outreach_writer import agent as writer
from app.connectors.inroad_api.tools import DraftRefused, DraftRejected

BRIEF = {
    "format": "message",
    "journey": "meet_people",
    "recipient": {"name": "Ana Meet", "first_name": "Ana", "title": "PM", "org": "Meet Co"},
    "purpose_intro": "The sender wants to meet them.",
    "ask_rules": "Ask for a short call.",
    "facts": [
        {
            "id": "source-0",
            "text": "Ana spoke at PyCon on queues.",
            "strength": 2,
            "quotable": True,
            "source_url": "https://meet.example/0",
        },
        {"id": "why", "text": "Their queue work matches.", "strength": 1, "quotable": False},
    ],
    "sender": "## Sender\nSkills: Python",
    "style": "",
    "greeting": None,
    "earlier": [],
    "min_words": 30,
    "max_words": 75,
    "max_subject_chars": 60,
}


class _Api:
    def __init__(self, *outcomes: Any, brief: dict[str, Any] = BRIEF) -> None:
        self._outcomes = list(outcomes)
        self.brief = brief
        self.submitted: list[dict[str, Any]] = []

    async def outreach_brief(self, user_id, goal_id, person_id, sequence_index, angle=""):
        return self.brief

    async def submit_outreach(self, user_id, goal_id, person_id, sequence_index, **body):
        self.submitted.append(body)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _Model:
    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.schemas: list[type[BaseModel]] = []

    def __call__(self, choice, schema):
        self.schemas.append(schema)
        return self

    async def ainvoke(self, prompt: str):
        self.prompts.append(prompt)
        fields = self.schemas[-1].model_fields
        values = {name: f"{name} text" for name in fields}
        return self.schemas[-1](**values)


SAVED = {
    "email_subject": "PyCon talk",
    "email_body": "Hi Ana,\n\nbody",
    "linkedin_message": "Hi Ana, body",
    "sending": "manual",
}


async def _choice():
    return object()


@pytest.fixture
def model(monkeypatch) -> _Model:
    fake = _Model()
    monkeypatch.setattr(writer, "structured", fake)
    return fake


async def _write(api, **kwargs):
    return await writer.write(api, _choice, uuid.uuid4(), "goal", "person", **kwargs)


async def test_it_writes_from_the_brief_and_saves(model):
    api = _Api(SAVED)

    written = await _write(api, angle="a short call", hold=True)

    assert written.subject == "PyCon talk" and written.sending == "manual"
    [sent] = api.submitted
    assert sent["hold"] is True and sent["angle"] == "a short call"
    prompt = model.prompts[0]
    assert "Ana spoke at PyCon" in prompt and "Skills: Python" in prompt
    assert "30 to 75 words" in prompt and "a short call" in prompt


@pytest.mark.parametrize("schema", [writer.Message, writer.FounderMessage])
def test_a_subject_line_written_into_the_message_is_taken_out(schema):
    fields = {name: "x" for name in schema.model_fields}

    made = schema.model_validate({**fields, "message": "Subject: Your covers\n\nI saw your post."})
    kept = schema.model_validate({**fields, "message": "The subject: covers."})

    assert made.message == "I saw your post."
    assert kept.message == "The subject: covers."


async def test_a_refused_message_is_written_again_with_the_reason(model):
    api = _Api(DraftRejected("it states 40, which is not in the facts"), SAVED)

    await _write(api)

    assert len(model.prompts) == 2 and "it states 40" in model.prompts[1]


async def test_it_gives_up_after_three_refusals(model):
    api = _Api(*[DraftRejected("too long")] * 3)

    with pytest.raises(DraftRefused) as refused:
        await _write(api)

    assert refused.value.code == "draft_not_usable" and len(model.prompts) == 3


async def test_a_founder_brief_asks_for_the_linkedin_message_too(model):
    brief = {**BRIEF, "format": "founder", "greeting": "Hi Ana,", "facts": []}
    api = _Api(SAVED, brief=brief)

    await _write(api)

    assert "linkedin_message" in model.schemas[0].model_fields
    assert "Start the email with exactly: Hi Ana," in model.prompts[0]
    assert api.submitted[0]["linkedin_message"] == "linkedin_message text"


async def test_a_follow_up_is_told_what_was_sent_before(model):
    brief = {**BRIEF, "earlier": [{"sequence_index": 0, "subject": "Hello", "body": "Hi Ana, x"}]}
    api = _Api(SAVED, brief=brief)

    await _write(api, sequence_index=1)

    assert "follow-up" in model.prompts[0] and "Hi Ana, x" in model.prompts[0]
