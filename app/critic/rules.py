"""The critic's rules for every candidate: grounded (has a source and a
domain) and new (not already saved by the person)."""

from __future__ import annotations

from typing import Any


def keep(item: dict[str, Any], saved_domains: frozenset[str]) -> bool:
    domain = (item.get("domain") or "").lower()
    return bool(domain and item.get("source")) and domain not in saved_domains
