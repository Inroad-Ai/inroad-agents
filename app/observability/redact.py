"""What a data call sent and got back, made safe to keep and short enough to show.

Secrets are replaced by "hidden" wherever they sit, long text and long lists are cut,
and a call that reads a person's model key keeps only a note, never the answer."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

import httpx

from app.observability.private import without_person

HIDDEN = "hidden"
MAX_TEXT = 2_000
MAX_ITEMS = 50
MAX_BYTES = 20_000
MAX_DEPTH = 8
KEY_NOTE = {"note": "model key fetched"}

_SECRET = re.compile(
    r"key|token|secret|password|authorization|credential|cookie|capability|phone", re.IGNORECASE
)
# Reads of a person's model choice carry their own provider key in the answer.
_MODEL_KEY_PATH = re.compile(r"/llm/[^/]+/?$")
_VERBS = {"GET": "Read", "POST": "Send", "PUT": "Update", "PATCH": "Update", "DELETE": "Delete"}
_SKIP = {"internal", "v1", "v2", "api", "users"}
_NAMES = {"llm": "model settings", "context": "person's context"}


def redact(value: Any, depth: int = 0) -> Any:
    """`value` with secret fields hidden, text and lists cut to a readable size."""
    if depth > MAX_DEPTH:
        return "…"
    if isinstance(value, dict):
        return {
            str(k): HIDDEN if _SECRET.search(str(k)) else redact(v, depth + 1)
            for k, v in value.items()
        }
    if isinstance(value, list | tuple):
        items = [redact(v, depth + 1) for v in value[:MAX_ITEMS]]
        if len(value) > MAX_ITEMS:
            items.append(f"… {len(value) - MAX_ITEMS} more")
        return items
    if isinstance(value, str):
        return value if len(value) <= MAX_TEXT else f"{value[:MAX_TEXT]}… ({len(value)} chars)"
    if value is None or isinstance(value, bool | int | float):
        return value
    return redact(str(value), depth + 1)


def bounded(value: Any) -> Any:
    """`redact`, then cut to MAX_BYTES as JSON so one row never grows without end."""
    safe = redact(value)
    text = json.dumps(safe, default=str)
    if len(text) <= MAX_BYTES:
        return safe
    return {"truncated": True, "preview": text[:MAX_BYTES]}


def reads_model_key(path: str, scope: str) -> bool:
    return scope == "llm:keys" or bool(_MODEL_KEY_PATH.search(path))


def _has_key_field(value: Any, depth: int = 0) -> bool:
    if depth > MAX_DEPTH:
        return False
    if isinstance(value, dict):
        return any(
            "api_key" in str(k).lower() or _has_key_field(v, depth + 1) for k, v in value.items()
        )
    if isinstance(value, list):
        return any(_has_key_field(v, depth + 1) for v in value[:MAX_ITEMS])
    return False


def sent(params: dict[str, Any] | None, body: Any) -> dict[str, Any] | None:
    data = {k: v for k, v in (("params", params), ("body", body)) if v not in (None, {}, [])}
    return bounded(data) if data else None


def got_back(response: httpx.Response, *, model_key: bool) -> dict[str, Any]:
    out: dict[str, Any] = {"status": response.status_code, "bytes": len(response.content)}
    if model_key:
        out["body"] = KEY_NOTE
        return out
    if not response.content:
        return out
    try:
        body: Any = response.json()
    except ValueError:
        out["body"] = redact(response.text)
        return out
    out["body"] = KEY_NOTE if _has_key_field(body) else bounded(_without_its_person(body))
    return out


def _without_its_person(body: Any) -> Any:
    """An answer that says who the person is (a `user` block) is cleaned here, since it is
    recorded before anything else knows their name."""
    user = body.get("user") if isinstance(body, dict) else None
    if not isinstance(user, dict):
        return body
    name, email = (v if isinstance(v, str) else None for v in (user.get("name"), user.get("email")))
    return without_person(body, name, email)


def _is_id(segment: str) -> bool:
    if segment.isdigit():
        return True
    try:
        uuid.UUID(segment)
    except ValueError:
        return False
    return True


def label(name: str) -> str:
    """'inroad-api GET /internal/v1/users/<id>/llm/agent' → 'Read model settings'."""
    parts = name.split(" ", 2)
    if len(parts) < 3:
        return name
    _, method, path = parts
    words = [s for s in path.split("?")[0].strip("/").split("/") if s and not _is_id(s)]
    words = [s for s in words if s.lower() not in _SKIP]
    if "llm" in words:
        resource = _NAMES["llm"]
    elif words:
        resource = " ".join(_NAMES.get(w, w) for w in words[-2:])
    else:
        resource = "data"
    verb = _VERBS.get(method.upper(), method.title())
    return f"{verb} {resource.replace('_', ' ').replace('-', ' ')}"


def summary(output: Any) -> str | None:
    """'12 results', '404 Not Found' or '200 OK', from what a data call saved."""
    if not isinstance(output, dict) or "status" not in output:
        return None
    status = output["status"]
    if not isinstance(status, int):
        return None
    if status >= 400:
        return f"{status} {httpx.codes.get_reason_phrase(status)}".strip()
    body = output.get("body")
    items = body.get("items") if isinstance(body, dict) else body
    if isinstance(items, list):
        return f"{len(items)} result" + ("" if len(items) == 1 else "s")
    return f"{status} {httpx.codes.get_reason_phrase(status)}".strip()


def described(kind: str, name: str, output: Any) -> dict[str, str | None]:
    """The plain label and summary a step shows; only data calls have them."""
    if kind != "data_call":
        return {"label": None, "summary": None}
    return {"label": label(name), "summary": summary(output)}
