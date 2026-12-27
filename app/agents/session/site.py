"""Which website is a company's own. A page that names a company is often someone else's
(a news site, a directory, an awards list), and the model tends to give that page's site as
the company's. Nothing here trusts the model: a site is accepted only when it is named for
the company, or our own data already holds that company there."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from typing import Any
from urllib.parse import urlsplit

_LEGAL = frozenset(
    {"the", "ltd", "limited", "inc", "incorporated", "llc", "llp", "plc", "gmbh", "ag", "ab"}
    | {"as", "oy", "bv", "nv", "sa", "srl", "spa", "pty", "pvt", "private", "co", "corp"}
    | {"corporation", "company", "group", "holding", "holdings"}
)
_PREFIXES = ("get", "try", "use", "join", "hello", "we", "the")
_DOMAIN = re.compile(r"\b(?:[a-z0-9-]+\.)+[a-z]{2,}\b")
# Shorter names are inside too many unrelated words ("meta" in "metalwire").
MIN_INSIDE = 5


def host_of(url: str) -> str:
    return (urlsplit(url).hostname or "").lower().removeprefix("www.")


def _name_words(name: str) -> list[str]:
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    words = re.findall(r"[a-z0-9]+", plain.replace("'", ""))
    return [w for w in words if w not in _LEGAL] or words


def same_name(a: str, b: str) -> bool:
    return "".join(_name_words(a)) == "".join(_name_words(b)) != ""


def named_for(name: str, host: str) -> bool:
    """`host` carries the company's name: whole, shortened to its first words, or as initials."""
    words = _name_words(name)
    whole = "".join(words)
    starts = {"".join(words[:n]) for n in range(1, len(words) + 1)}
    initials = "".join(w[0] for w in words)
    parts = host.lower().removeprefix("www.").split(".")
    if "gov" in parts:  # a city's site is not that of a business named after the city
        return False
    for part in parts[:-1]:
        label = part.replace("-", "")
        labels = {label} | {label.removeprefix(p) for p in _PREFIXES if label.startswith(p)}
        if any(len(at) >= 3 and at in starts for at in labels):
            return True
        if len(label) >= MIN_INSIDE and whole.startswith(label):
            return True
        if len(whole) >= MIN_INSIDE and label.startswith(whole):
            return True
        if len(words) >= 3 and label == initials:
            return True
    return False


def _first(name: str, hosts: Iterable[str]) -> str | None:
    """The host named for the company, one with its whole name before one with a part."""
    whole = "".join(_name_words(name))
    ours = [h for h in hosts if named_for(name, h)]
    return min(ours, key=lambda h: whole not in h.replace("-", ""), default=None)


def known_site(name: str, page_url: str, page_text: str, seen: Iterable[str]) -> str | None:
    """The company's site among those already in hand: the page's own, one written on the
    page, or one a search returned."""
    written = [d.removeprefix("www.") for d in _DOMAIN.findall(page_text.lower())]
    return _first(name, [host_of(page_url), *written, *seen])


async def held_site(name: str, sourcing: Any) -> str | None:
    """The site our own data holds for exactly this name, when only one company has it."""
    rows = await sourcing.search_companies(q=name, limit=10)
    domains = {r["domain"] for r in rows if same_name(name, r.get("name") or "")}
    return domains.pop() if len(domains) == 1 else None


async def searched_site(name: str, industry: str | None, sourcing: Any) -> str | None:
    """One web search for the company's site; a result counts only when it is named for it."""
    query = " ".join(p for p in (name, industry, "official website") if p)[:200]
    found = await sourcing.web_search(query)
    return _first(name, [host_of(r["url"]) for r in found.get("results", [])[:8]])
