"""What must not be recorded: the person's name, anyone's email or phone number, and
anything that came from a file or picture they attached. Applied before a record leaves
this service."""

from __future__ import annotations

import re
from typing import Any

NAME, EMAIL, PHONE = "[name]", "[email]", "[phone]"
NOT_KNOWN = "[left out: the person's name was not known]"
FILE_LEFT_OUT = "[file content left out]"
PICTURE_LEFT_OUT = "[picture left out]"
# The look-behind starts a match only where a word starts, so long text stays fast.
_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(
    r"(?<![\w+])\+\d[\d ().-]{7,}\d"  # international
    # Local forms. Never part of a longer word or number, so dates, ids and money stay.
    r"|(?<![\w+.,/$#-])(?:"
    r"\(\d{3}\)[ .-]?\d{3}[ .-]\d{4}"  # (415) 555-0132
    r"|\d{3}([.-])\d{3}\1\d{4}"  # 415-555-0132
    r"|0(?=[1-9])(?:[ -]?\d){9,10}"  # 0300 1234567, 020 7946 0958
    r")(?![\w-]|[.,]\d)"
)
# A part of a name shorter than this ("Al") would hit too much other text.
MIN_NAME = 3
_FILE_ID = re.compile(r"^f\d+$")
# How an attached file is listed in the agent's instructions, with its columns.
_FILE_LINE = re.compile(r'^\{"id": "f\d+",.*\}$', re.MULTILINE)
# Message fields that hold our own words, never the person's.
_LABELS = {"role", "type"}
_TEXT_PARTS = {
    "text",
    "output_text",
    "input_text",
    "reasoning",
    "thinking",
    "tool_use",
    "tool_call",
}


def person_pattern(name: str | None, email: str | None) -> re.Pattern[str] | None:
    """The email and the full name in any case, and each part of the name. A part matches
    with its capital, so "will" stays and "Will" goes: a lost word costs less than a leaked
    name."""
    options = [rf"(?i:{re.escape(email)})"] if email else []
    names = name.split() if name else []
    if len(names) > 1:
        options.append(rf"(?i:{r'\s+'.join(map(re.escape, names))})")
    for part in sorted({n for n in names if len(n) >= MIN_NAME}, key=len, reverse=True):
        forms = {part, part.title(), part.upper()}
        options += [re.escape(form) for form in sorted(forms)]
    return re.compile(rf"(?<!\w)(?:{'|'.join(options)})(?!\w)") if options else None


def without_person(value: Any, name: str | None, email: str | None) -> Any:
    pattern = person_pattern(name, email)
    return _replace(value, pattern) if pattern else value


def _replace(value: Any, pattern: re.Pattern[str]) -> Any:
    if isinstance(value, str):
        return pattern.sub(lambda m: EMAIL if "@" in m.group() else NAME, value)
    if isinstance(value, dict):
        return {k: v if k in _LABELS else _replace(v, pattern) for k, v in value.items()}
    if isinstance(value, list):
        return [_replace(v, pattern) for v in value]
    return value


def without_contacts(value: Any) -> Any:
    """Every email and phone number, whoever they belong to."""
    if isinstance(value, str):
        return _PHONE.sub(PHONE, _EMAIL.sub(EMAIL, value))
    if isinstance(value, dict):
        return {without_contacts(k): without_contacts(v) for k, v in value.items()}
    if isinstance(value, list):
        return [without_contacts(v) for v in value]
    return value


def reads_file(args: Any) -> bool:
    """Whether a tool was asked to use an attached file ("f1"), at any depth."""
    if isinstance(args, dict):
        return any(
            (k == "file" and isinstance(v, str) and bool(_FILE_ID.match(v.strip())))
            or reads_file(v)
            for k, v in args.items()
        )
    return isinstance(args, list) and any(reads_file(v) for v in args)


def has_picture(messages: list[dict[str, Any]]) -> bool:
    return any(_is_attachment(p) for m in messages for p in _parts(m))


def without_attachments(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Saved messages (`messages_to_dict`) with pictures and files replaced by a note, and
    with the answers of tools that read an attached file."""
    file_calls: set[str] = set()
    out = []
    for message in messages:
        data = dict(message.get("data") or {})
        file_calls |= {
            c["id"] for c in data.get("tool_calls") or [] if c.get("id") and reads_file(c["args"])
        }
        if data.get("tool_call_id") in file_calls:
            data["content"] = FILE_LEFT_OUT
            data.pop("artifact", None)
        elif message.get("type") == "system" and isinstance(data.get("content"), str):
            data["content"] = _FILE_LINE.sub(FILE_LEFT_OUT, data["content"])
        elif isinstance(data.get("content"), list):
            data["content"] = [
                {"type": "text", "text": PICTURE_LEFT_OUT} if _is_attachment(p) else p
                for p in data["content"]
            ]
        out.append({**message, "data": data})
    return out


def _parts(message: dict[str, Any]) -> list[Any]:
    content = (message.get("data") or {}).get("content")
    return content if isinstance(content, list) else []


def _is_attachment(part: Any) -> bool:
    """Any part that is not known text: a new kind of attachment is left out too."""
    return isinstance(part, dict) and part.get("type") not in _TEXT_PARTS
