"""Where recorded rows go: straight to LangSmith (langsmith_write.py). Nothing is saved in
our own database."""

from __future__ import annotations

import json
from typing import Any

from app.observability.langsmith_write import LangSmithWriter


def jsonable(value: Any) -> Any:
    """A JSON copy taken now, so later changes to the object are not recorded,
    without NUL characters, which many readers refuse."""
    if value is None:
        return None
    try:
        text = json.dumps(value, default=str, ensure_ascii=False)
    except (TypeError, ValueError):  # e.g. a circular reference: never fail the caller
        return {"unsaved": type(value).__name__}
    copy = json.loads(text)
    return _without_nul(copy) if "\\u0000" in text else copy


def _without_nul(value: Any) -> Any:
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, list):
        return [_without_nul(v) for v in value]
    if isinstance(value, dict):
        return {_without_nul(k): _without_nul(v) for k, v in value.items()}
    return value


writer = LangSmithWriter()
