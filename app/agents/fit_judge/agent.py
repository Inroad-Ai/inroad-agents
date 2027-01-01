"""Fit Judge: deterministic, explainable scoring of candidates against the
goal. No model. Drops anything without a source (the critic's rule),
anything already saved, and anything under the fit floor."""

from __future__ import annotations

import re
from typing import Annotated, Any

from pydantic import BaseModel, Field

from app.agents.fit_judge.places import excluded_countries, in_regions, open_to
from app.catalog.base import MissionContext, MissionResult, SubAgent
from app.critic.rules import drop_reason

Term = Annotated[str, Field(min_length=2, max_length=100)]


class Brief(BaseModel):
    target_roles: list[Term] = Field(default_factory=list, max_length=6)
    terms: list[Term] = Field(default_factory=list, max_length=6)
    min_score: int = Field(default=40, ge=0, le=100)
    limit: int = Field(default=20, ge=1, le=40)


# Words that carry no meaning in a title or a description.
_STOP = frozenset({"and", "the", "for", "with", "inc", "ltd", "llc", "company", "companies"})


def _words(text: str | None) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in _STOP}


def home_country(location: str | None) -> str | None:
    """'Berlin, DE' -> 'DE': the profile keeps the country code last."""
    last = (location or "").rsplit(",", 1)[-1].strip()
    if not re.fullmatch(r"[A-Z]{2}", last):
        return None
    # People write UK; postings carry the ISO code GB.
    return "GB" if last == "UK" else last


def country_of(place: dict[str, Any] | None) -> str | None:
    """The country code inroad-api worked out for a profile or goal ("Lahore,
    Pakistan" -> "PK"), else what `home_country` reads from its location."""
    code = (place or {}).get("country")
    if isinstance(code, str) and re.fullmatch(r"[A-Z]{2}", code):
        return "GB" if code == "UK" else code
    return home_country((place or {}).get("location"))


# inroad-api's `match_fit._REMOTE`: many boards only say it in the location.
_REMOTE = re.compile(r"\bremote\b|home[- ]based|work from home|\bwfh\b|distributed", re.I)

NO_LOCATION = "Add your location to check the place"
ELSEWHERE = "Outside your country, kept because nothing matched there"


def place_check(item: dict[str, Any], profile: dict[str, Any] | None) -> str:
    """Whether the person could take this role where it is: "fits", "no",
    "unknown" (onsite or hybrid work, and no home country on the profile yet)
    or "elsewhere" (onsite or hybrid in another country: a fallback, see `run`).
    Follows inroad-api's `match_fit.location_fit` (what Today uses), except
    that a remote role fits a remote person with no location, and an unknown
    home does not drop an onsite role: the person is asked for it instead.
    Relocation passes here; inroad-api also wants a relocation offer, which
    agents can't see."""
    prefs = set((profile or {}).get("work_preference") or [])
    regions = list((profile or {}).get("regions") or [])
    country = item.get("country")
    home = country_of(profile)
    if not prefs:
        return "fits"
    if "relocation" in prefs:
        # Anywhere in the regions they chose (or at home); no region means anywhere.
        return "fits" if not country or country == home or in_regions(country, regions) else "no"
    workplace = item.get("workplace_type")
    remote = workplace == "remote" or any(_REMOTE.search(p) for p in item.get("locations") or [])
    if "remote" in prefs and remote:
        # Remote from where the person works: any remote role when they gave no place.
        return "fits" if open_to(country, item.get("locations") or [], home) else "no"
    if not prefs & {"onsite", "hybrid"} or workplace == "remote":
        return "no"
    if not home:
        return "unknown"
    if country == home:
        return "fits"
    return "elsewhere" if country and in_regions(country, regions) else "no"


def is_left_out(item: dict[str, Any], profile: dict[str, Any] | None) -> bool:
    """The posting is in a country or region the person said never to show."""
    country = item.get("country")
    left_out = (profile or {}).get("excluded_places") or []
    return bool(country) and str(country).upper() in excluded_countries(list(left_out))


# Copied from inroad-api's match_fit (seniority_fit, role_fit): agent matches
# must pass the same rules Today applies, or they never show there.
_JUNIOR = re.compile(r"\b(junior|jr\.?|intern|internship|graduate|entry[- ]level|trainee)\b", re.I)
_SENIOR = re.compile(r"\b(senior|sr\.?|snr\.?|lead(?!\s+gen))\b", re.I)
_TEAM_LEADER = re.compile(r"\bteam\s+(?:leader|manager)\b", re.I)
_EXPERIENCED = re.compile(r"\bexperienced\b", re.I)
# A staff nurse or staff accountant is the ordinary qualified grade.
_STAFF = re.compile(
    r"\b(staff(?!\s+(?:nurse|midwife|accountant|pharmacist|physician|physiotherapist|therapist|"
    r"radiographer|teacher)\b)|principal|head of|director|vp|vice president|chief)\b",
    re.I,
)
_MANAGES = re.compile(
    r"\b(engineering|software|development|data|design|team|analytics|analysis|insights?|"
    r"intelligence|bi|reporting)\s+manager\b|\bmanager,|"
    r"\bmanager\s+of\s+(?:data|analytics|engineering|software|development|design|insights?)\b",
    re.I,
)
_MANAGES_THEM = re.compile(
    r"\b(analysts?|engineers?|developers?|designers?|scientists?)\s+manager\b", re.I
)
# A job of its own, not a step up: "Product Manager, Payments" is what a product manager wants.
_MANAGER_JOBS = re.compile(r"\b(product|qa)\s+manager\b", re.I)


def senior_level(title: str) -> str | None:
    """ "staff" or "senior" when a title names a level above mid."""
    if _STAFF.search(title):
        return "staff"
    return "senior" if _SENIOR.search(title) else None


def level_fits(title: str, profile: dict[str, Any] | None) -> bool:
    """Seniority and management, as inroad-api judges them."""
    if profile is None:
        return True
    years = profile.get("experience_years")
    targets = profile.get("target_roles") or []
    # With no dated work, only junior targets say the person is starting out.
    starting = years < 2 if years is not None else _all_junior(targets)
    # Unlike inroad-api, unknown years alone do not drop a staff-level title.
    if _STAFF.search(title) and (starting or (years is not None and years < 7)):
        return False
    if _JUNIOR.search(title) and years is not None and years >= 3:
        return False
    if _SENIOR.search(title) and (starting or (years is not None and years < 3)):
        return False
    if _EXPERIENCED.search(title) and starting:
        return False
    if _TEAM_LEADER.search(title) and starting and not any(map(_TEAM_LEADER.search, targets)):
        return False
    return not _only_manages(title, targets)


def _all_junior(targets: list[str]) -> bool:
    return bool(targets) and all(map(_JUNIOR.search, targets))


def _only_manages(title: str, targets: list[str]) -> bool:
    """Managing people is a different job, unless a target role asks for it."""
    asked = [role for role in targets if "manager" in _words(role)]
    if _MANAGES_THEM.search(title) and not asked:
        return True
    # "Store Manager, Lahore" is the store manager job they asked for.
    if any(re.search(rf"\b{re.escape(role.strip())}\b", title, re.I) for role in asked):
        return False
    if _manager_jobs(title) & _manager_jobs(*targets):
        return False
    return bool(_MANAGES.search(title)) and not any(map(_MANAGES.search, targets))


def _manager_jobs(*titles: str) -> set[str]:
    return {name.lower() for title in titles for name in _MANAGER_JOBS.findall(title)}


DROPPED = (
    "already_saved",
    "no_source",
    "excluded_place",
    "place",
    "level",
    "title_words",
    "below_floor",
)


def _judge(
    item: dict[str, Any],
    brief: Brief,
    profile: dict[str, Any] | None,
    *,
    elsewhere_ok: bool = False,
) -> tuple[int, list[str], str | None]:
    """The score, its reasons, and when the score is 0 why: "place", "level"
    or "title_words" (nothing in the title or description matched)."""
    title = _words(item.get("matched_role_title"))
    overlap = max(
        (len(title & _words(r)) / max(len(_words(r)), 1) for r in brief.target_roles),
        default=0.0,
    )
    raw_title = str(item.get("matched_role_title") or "")
    place = place_check(item, profile)
    lost: str | None = None
    role_fit = overlap
    if title and overlap >= 1.0:
        if place == "no" or (place == "elsewhere" and not elsewhere_ok):
            role_fit, lost = 0.0, "place"
        elif not level_fits(raw_title, profile):
            role_fit, lost = 0.0, "level"
    described = _words(f"{item.get('name')} {item.get('industry')}")
    term_fit = max(
        (len(described & _words(t)) / max(len(_words(t)), 1) for t in brief.terms),
        default=0.0,
    )
    # A role must match fully (every word of one target role), a description
    # at least half its words: one shared word like "engineer" is not a fit.
    relevant_role = role_fit >= 1.0
    relevant_term = term_fit >= 0.5
    if not (relevant_role or relevant_term):
        return 0, [], lost or "title_words"
    points, reasons = 30, []
    if relevant_role:
        points += 40
        reasons.append(f"Role matches what you are looking for ({item['matched_role_title']})")
        if place == "unknown":
            reasons.append(NO_LOCATION)
        if place == "elsewhere":
            reasons.append(ELSEWHERE)
    if relevant_term:
        points += int(30 * term_fit)
        reasons.append("Fits the kind of company you described")
    if item.get("open_jobs"):
        points += 15
        reasons.append("Hiring now")
    return min(points, 100), reasons, None


def score(
    item: dict[str, Any], brief: Brief, profile: dict[str, Any] | None = None
) -> tuple[int, list[str]]:
    """Relevance first: a role overlap (at a place the person can work) or a
    description overlap is required, and only then do hiring and the overlap's
    strength add up. The search term that found an item is not evidence that it fits."""
    value, reasons, _ = _judge(item, brief, profile)
    return value, reasons


# The goal copies these from the profile and can change them: where to look wins
# over where the person lives (based in Pakistan, searching Canada).
_GOAL_PLACE = ("location", "work_preference", "regions")


def _profile_for_goal(ctx: MissionContext) -> dict[str, Any]:
    intent = ctx.goal.get("intent") or {}
    # Left-out places add up: what either the profile or the goal leaves out stays out.
    left_out = [*(ctx.profile.get("excluded_places") or []), *(intent.get("excluded_places") or [])]
    merged = {
        **ctx.profile,
        **{k: intent[k] for k in _GOAL_PLACE if intent.get(k)},
        "excluded_places": left_out,
    }
    if intent.get("location"):
        # The goal's own place: its country, never the profile's.
        merged["country"] = ctx.goal.get("country")
    return merged


async def run(ctx: MissionContext, brief: Brief, inputs: list[dict[str, Any]]) -> MissionResult:
    profile = _profile_for_goal(ctx)
    best: dict[str, dict[str, Any]] = {}
    dropped = dict.fromkeys(DROPPED, 0)
    elsewhere: list[dict[str, Any]] = []

    def consider(item: dict[str, Any], value: int, reasons: list[str]) -> None:
        current = best.get(item["domain"])
        if current is None or value > current["fit_score"]:
            best[item["domain"]] = {**item, "fit_score": value, "fit_reasons": reasons}

    for item in inputs:
        if reason := drop_reason(item, ctx.saved_domains):
            dropped[reason] += 1
            continue
        if is_left_out(item, profile):
            dropped["excluded_place"] += 1
            continue
        value, reasons, lost = _judge(item, brief, profile)
        if lost == "place" and place_check(item, profile) == "elsewhere":
            elsewhere.append(item)
        elif value < brief.min_score:
            dropped[lost or "below_floor"] += 1
        else:
            consider(item, value, reasons)
    # Home first: other countries only when nothing matched there.
    if best:
        dropped["place"] += len(elsewhere)
    for item in [] if best else elsewhere:
        value, reasons, lost = _judge(item, brief, profile, elsewhere_ok=True)
        if value < brief.min_score:
            dropped[lost or "below_floor"] += 1
        else:
            consider(item, value, reasons)
    ranked = sorted(best.values(), key=lambda i: i["fit_score"], reverse=True)[: brief.limit]
    return MissionResult(
        items=ranked,
        summary=f"{len(ranked)} fit your goal",
        sources=len(ranked),
        extra={"dropped": dropped},
    )


AGENT = SubAgent(
    name="fit_judge",
    label="Checking fit against your goal",
    description="Rule-based fit score and reasons; drops saved and unsourced items. "
    "Brief: target_roles, terms, min_score, limit.",
    brief_model=Brief,
    run=run,
)
