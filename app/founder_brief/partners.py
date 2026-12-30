"""Partners: the companies behind the tools a founder's product works with.
Our company data holds names and domains, not partnerships, so a company is
listed only when it is that tool's own maker, never because its name contains
the tool's ("Philanthropic" is not Anthropic)."""

from __future__ import annotations

import re
from typing import Any

# Matches come sorted by domain, so a short name can sit behind longer ones.
SEARCH_LIMIT = 100
_LEGAL = frozenset(
    {"inc", "ltd", "limited", "llc", "plc", "gmbh", "corp", "corporation", "co", "pbc", "ag", "sa"}
)


def _name(text: str | None) -> str:
    words = re.findall(r"[^\W_]+", (text or "").casefold())
    while len(words) > 1 and words[-1] in _LEGAL:
        words.pop()
    return "".join(words)


def maker_of(tool: str, companies: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The one company with the tool's whole name and a domain to match. Two
    of them, such as two companies called Linear, prove neither."""
    wanted = _name(tool)
    if not wanted:
        return None
    found = {
        c["domain"]: c
        for c in companies
        if c.get("domain")
        and _name(c.get("name")) == wanted
        and _name(c["domain"].split(".")[0]) == wanted
    }
    return next(iter(found.values())) if len(found) == 1 else None


def partner(tool: str, company: dict[str, Any], pages: list[dict[str, Any]]) -> dict[str, Any]:
    page = next((p for p in pages if _name(p.get("name")) == _name(tool)), None)
    return {
        "name": company["name"],
        "domain": company["domain"],
        "why": (
            f"Your site says your product works with {tool}"
            if page
            else f"You told us your product works with {tool}"
        ),
        "quote": page["quote"] if page else None,
        "url": page["url"] if page else None,
    }
