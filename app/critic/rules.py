"""The critic's rules for every candidate: grounded (has a source and a
domain) and new (not already saved by the person)."""

from __future__ import annotations

from typing import Any


def drop_reason(item: dict[str, Any], saved_domains: frozenset[str]) -> str | None:
    domain = (item.get("domain") or "").lower()
    if not (domain and item.get("source")):
        return "no_source"
    return "already_saved" if domain in saved_domains else None


def keep(item: dict[str, Any], saved_domains: frozenset[str]) -> bool:
    return drop_reason(item, saved_domains) is None
