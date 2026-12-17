"""Turns "also search in Canada" into the saved search preferences that change.
Values match what onboarding saves (inroad-api `models/profile`), so a chat edit
and the profile form always agree."""

from __future__ import annotations

import re
from typing import Any

REGIONS = (
    "pakistan",
    "middle_east",
    "gulf_saudi",
    "uae",
    "europe",
    "uk",
    "us",
    "canada",
    "worldwide",
)
WORK_PREFERENCES = ("remote", "hybrid", "onsite", "relocation")
LEFT_OUT_REGIONS = (
    "europe",
    "middle_east",
    "africa",
    "asia_pacific",
    "latin_america",
    "north_america",
)
_LOCATION = re.compile(r".+,\s*[A-Za-z]{2}")


class Rejected(ValueError):
    """A value we cannot save; the message goes back to the model to correct."""


def _choice(value: str, allowed: tuple[str, ...], what: str) -> str:
    clean = value.strip().lower()
    if clean not in allowed:
        raise Rejected(f'"{value}" is not a {what} we know. Use one of: {", ".join(allowed)}.')
    return clean


def _left_out(value: str) -> str:
    clean = value.strip()
    if len(clean) == 2 and clean.isalpha():
        return clean.upper()
    if clean.lower() in LEFT_OUT_REGIONS:
        return clean.lower()
    raise Rejected(
        f'"{value}": use a two-letter country code like IL, or one of: '
        f"{', '.join(LEFT_OUT_REGIONS)}."
    )


def _edited(current: list[str], add: list[str], remove: list[str]) -> list[str]:
    kept = [item for item in current if item not in remove]
    return kept + [item for item in dict.fromkeys(add) if item not in kept]


def plan_changes(
    profile: dict[str, Any],
    *,
    add_regions: list[str],
    remove_regions: list[str],
    add_work_preference: list[str],
    remove_work_preference: list[str],
    add_left_out_places: list[str],
    remove_left_out_places: list[str],
    location: str | None,
) -> dict[str, Any]:
    """Only the preferences that differ from what is saved. Empty when nothing changes."""
    regions_in = [_choice(r, REGIONS, "region") for r in add_regions]
    regions_out = [_choice(r, REGIONS, "region") for r in remove_regions]
    work_in = [_choice(w, WORK_PREFERENCES, "work preference") for w in add_work_preference]
    work_out = [_choice(w, WORK_PREFERENCES, "work preference") for w in remove_work_preference]
    places_in = [_left_out(p) for p in add_left_out_places]
    places_out = [_left_out(p) for p in remove_left_out_places]

    saved_regions = profile.get("regions") or []
    regions = _edited(saved_regions, regions_in, regions_out)
    if "worldwide" in regions:
        regions = ["worldwide"]
    # Regions only count for someone open to relocating, which is how onboarding asks for them.
    if set(regions_in) - set(saved_regions) and "relocation" not in work_out:
        work_in.append("relocation")
    work = _edited(profile.get("work_preference") or [], work_in, work_out)
    places = _edited(profile.get("excluded_places") or [], places_in, places_out)

    changes: dict[str, Any] = {}
    for key, new in (("regions", regions), ("work_preference", work), ("excluded_places", places)):
        if new != (profile.get(key) or []):
            changes[key] = new
    if location is not None and location.strip() != (profile.get("location") or ""):
        if not _LOCATION.fullmatch(location.strip()):
            raise Rejected('Give the location as "City, CC" with a two-letter country code.')
        changes["location"] = location.strip()[:200]
    return changes


def describe(changes: dict[str, Any]) -> str:
    labels = {
        "regions": "Where you would move",
        "work_preference": "Work preference",
        "excluded_places": "Places left out",
        "location": "Where you are",
    }
    parts = []
    for key, label in labels.items():
        if key in changes:
            value = changes[key]
            parts.append(f"{label}: {', '.join(value) if isinstance(value, list) else value}")
    return "; ".join(parts)
