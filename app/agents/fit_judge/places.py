"""The country sets behind a person's saved search preferences: the regions they
chose (`regions`) and the places they left out (`excluded_places`). Copied from
inroad-api's `match_fit` and `models/profile`, which onboarding writes them for;
a change there needs the same change here."""

from __future__ import annotations

import re


def _codes(codes: str) -> frozenset[str]:
    return frozenset(codes.split())


_EUROPE = _codes(
    "AL AD AT BY BE BA BG HR CY CZ DK EE FI FR DE GR HU IS IE IT LV LI LT LU MT MD MC ME NL "
    "MK NO PL PT RO SM RS SK SI ES SE CH UA GB VA XK"
)
_MIDDLE_EAST = _codes("AE SA QA KW BH OM JO LB IL IQ IR SY YE PS EG TR")
_AFRICA = _codes(
    "DZ AO BJ BW BF BI CV CM CF TD KM CG CD CI DJ EG GQ ER SZ ET GA GM GH GN GW KE LS LR LY "
    "MG MW ML MR MU MA MZ NA NE NG RW ST SN SC SL SO ZA SS SD TZ TG TN UG ZM ZW"
)
_APAC = _codes(
    "PK IN BD LK NP BT MV AF CN HK MO TW JP KR KP MN SG MY ID PH VN TH KH LA MM BN TL AU NZ PG FJ"
)
_LATAM = _codes("MX GT BZ HN SV NI CR PA CU DO HT JM PR CO VE EC PE BO PY UY AR CL BR")
_NORTH_AMERICA = frozenset({"US", "CA"})
_GULF = _codes("SA AE QA KW BH OM")

# Onboarding's region choices; None is anywhere.
REGION_COUNTRIES: dict[str, frozenset[str] | None] = {
    "pakistan": frozenset({"PK"}),
    "middle_east": _MIDDLE_EAST,
    "gulf_saudi": _GULF,
    "uae": frozenset({"AE"}),
    "europe": _EUROPE,
    "uk": frozenset({"GB"}),
    "us": frozenset({"US"}),
    "canada": frozenset({"CA"}),
    "worldwide": None,
}
# Regions a person can leave out; anything else they leave out is an ISO country code.
EXCLUDED_REGION_COUNTRIES: dict[str, frozenset[str]] = {
    "europe": _EUROPE,
    "middle_east": _MIDDLE_EAST,
    "africa": _AFRICA,
    "asia_pacific": _APAC,
    "latin_america": _LATAM,
    "north_america": _NORTH_AMERICA,
}


def excluded_countries(places: list[str]) -> frozenset[str]:
    codes: set[str] = set()
    for place in places:
        codes |= EXCLUDED_REGION_COUNTRIES.get(place, {place.upper()})
    return frozenset(codes)


def in_regions(country: str, regions: list[str]) -> bool:
    """Whether a country is inside the regions the person chose (none, or
    worldwide, means anywhere)."""
    allowed: set[str] = set()
    for region in regions:
        members = REGION_COUNTRIES.get(region)
        if members is None:
            return True
        allowed |= members
    return not regions or country in allowed


_EVERYWHERE = re.compile(r"\b(worldwide|anywhere|global|globally|international)\b", re.I)
_REGION_TEXT: tuple[tuple[re.Pattern[str], frozenset[str]], ...] = (
    (re.compile(r"\bemea\b", re.I), _EUROPE | _MIDDLE_EAST | _AFRICA),
    (re.compile(r"\b(europe|european union|eu)\b", re.I), _EUROPE),
    (re.compile(r"\b(middle east|mena|gcc|gulf)\b", re.I), _MIDDLE_EAST),
    (re.compile(r"\b(apac|asia[- ]pacific|asia|south asia)\b", re.I), _APAC),
    (re.compile(r"\b(latam|latin america|south america)\b", re.I), _LATAM),
    (re.compile(r"\b(north america|americas)\b", re.I), _NORTH_AMERICA | _LATAM),
)


def open_to(country: str | None, locations: list[str], home: str | None) -> bool:
    """Whether a remote posting can be worked from the person's country: no place
    to work from means anywhere, and a posting that names no place restricts nothing."""
    text = " ".join(locations)
    if not home or home == country or not (country or text):
        return True
    if _EVERYWHERE.search(text):
        return True
    return any(pattern.search(text) and home in members for pattern, members in _REGION_TEXT)
