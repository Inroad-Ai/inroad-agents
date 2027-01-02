"""Data call bodies are kept safe and small before they are saved."""

from __future__ import annotations

import json
import uuid

from app.observability import redact


def test_secret_fields_are_hidden_at_any_depth() -> None:
    value = {
        "user": {"API_Key": "a", "Authorization": "b", "name": "Ada"},
        "items": [{"refresh_token": "c", "title": "Engineer"}],
        "cookie": "d",
    }
    assert redact.redact(value) == {
        "user": {"API_Key": "hidden", "Authorization": "hidden", "name": "Ada"},
        "items": [{"refresh_token": "hidden", "title": "Engineer"}],
        "cookie": "hidden",
    }


def test_long_text_and_long_lists_are_cut() -> None:
    cut = redact.redact({"text": "x" * 5_000, "rows": list(range(80))})
    assert cut["text"].startswith("x" * redact.MAX_TEXT)
    assert cut["text"].endswith("(5000 chars)")
    assert cut["rows"][: redact.MAX_ITEMS] == list(range(redact.MAX_ITEMS))
    assert cut["rows"][-1] == "… 30 more"


def test_a_huge_body_is_kept_as_a_truncated_preview() -> None:
    kept = redact.bounded({"rows": [{"text": "y" * 1_900} for _ in range(40)]})
    assert kept["truncated"] is True
    assert len(json.dumps(kept)) < redact.MAX_BYTES + 200


def test_model_key_reads_are_recognised_by_path_or_scope() -> None:
    assert redact.reads_model_key("/internal/v1/users/u/llm/agent_reader", "x")
    assert redact.reads_model_key("/anything", "llm:keys")
    assert not redact.reads_model_key("/internal/v1/users/u/llm/agent/rejected", "write")


def test_labels_and_summaries_are_plain_words() -> None:
    assert (
        redact.label(f"inroad-api GET /internal/v1/users/{uuid.uuid4()}/llm/agent_reader")
        == "Read model settings"
    )
    assert redact.label("inroad-sourcing POST /v1/companies/search") == "Send companies search"
    assert redact.summary({"status": 200, "body": {"items": [1, 2]}}) == "2 results"
    assert redact.summary({"status": 404, "bytes": 0}) == "404 Not Found"
    assert redact.summary({"status": 200, "body": {"ok": True}}) == "200 OK"
    assert redact.described("agent", "planner", None) == {"label": None, "summary": None}
