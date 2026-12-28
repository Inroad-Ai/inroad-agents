"""What code decides during intake, so the model never does: when the card is
ready, which gap to ask about, what a question may say, and how it ends."""

from __future__ import annotations

import re
from dataclasses import dataclass

from pydantic import BaseModel, Field

from app.agents.intake.card import (
    MAX_QUOTE,
    MAX_VALUE,
    SLOTS,
    Basis,
    Card,
    Fact,
    Path,
    Slot,
    SlotName,
    quote_is_in,
)

MAX_QUESTIONS = 4
# Only these decide whether we can plan, so only these are ever asked about. Place and
# constraints are kept when the person volunteers them.
ESSENTIAL = ("situation", "goal", "field")


def essentials(card: Card) -> tuple[str, ...]:
    """A job search also needs where and how they would work: remote, hybrid, relocating."""
    if card.path is not None and card.path.journey == "job_seeker":
        return (*ESSENTIAL, "place")
    return ESSENTIAL


MAX_QUESTION_CHARS = 140
MAX_CHOICES = 6
MAX_CHOICE_CHARS = 40
_TRUSTED = {"told", "verified", "likely"}
_FACT_TITLES = ("Role", "Latest title")

# Words after "your health" or "have family" that make it a business, not the person.
_BUSINESS = (
    r"(?!(?:['’]s)?[\s-]+(?:(?:run|owned)[\s-]+)?(?:tech|care|device|start.?up|compan|business|"
    r"office|organi[sz]ation|product|app|platform|sector|industry|research|science|book|data))"
)
# Age, health, religion, family, nationality and the like are never asked. Words that also name
# an industry (health, family, children, politics, partner) count only when aimed at the person.
_PERSONAL_TOPICS = (
    r"age|how old|birth\w*",
    r"(?:your|any) (?:(?:mental|physical) )?(?:health|medical)" + _BUSINESS,
    r"(?:health|medical) (?:condition|history|issue|problem|reason|need|restriction|leave)s?",
    r"disab\w*|illness\w*|pregnan\w*",
    r"religio\w*|faith|church|mosque",
    r"married|marital|spouse|wife|husband|life partner",
    r"(?:have|your|any|support\w*|car(?:e|ing) for)(?: \w+)? (?:children|kids|family|partner)"
    + _BUSINESS,
    r"how many (?:children|kids)|family (?:status|situation|plans?|commitments?)",
    r"nationalit\w*|citizen\w*|ethnic\w*|race|racial|caste|sexual\w*|gender\w*",
    r"your politic\w*|political (?:view|opinion|belief|affiliation|leaning|part)\w*",
    r"salary history",
)
_BANNED = re.compile(rf"\b(?:{'|'.join(_PERSONAL_TOPICS)})\b", re.IGNORECASE)

# Used when the model's question is missing or not allowed.
TEMPLATES: dict[str, tuple[str, list[str]]] = {
    "situation": (
        "What do you do right now?",
        [
            "I am a student",
            "I work at a company",
            "I run my own business",
            "Between jobs",
            "Freelancing",
            "Changing careers",
        ],
    ),
    "goal": (
        "What would a good next three months look like for you?",
        [
            "Find a job",
            "Find an internship",
            "Find customers",
            "Raise funding",
            "Learn about a field",
            "Meet the right people",
        ],
    ),
    "field": ("Which field or industry is this about?", []),
    "place": (
        "Where would you like to work?",
        [
            "Remote",
            "Hybrid",
            "On site near me",
            "Open to relocating",
            "Anywhere in my country",
            "Abroad",
        ],
    ),
    "constraints": ("Is there anything we should keep in mind, such as timing?", ["Nothing else"]),
}

OPTION_REASONS: dict[str, tuple[str, str]] = {
    "job_seeker": ("Job search", "You want a role, and companies hiring for it."),
    "founder": ("Find customers", "You sell something and want customers or investors for it."),
    "explore": ("Explore a field", "You want to understand an industry before you commit."),
    "meet_people": ("Meet people", "You want introductions to people in a field or a role."),
    "general": (
        "Something else",
        "Your goal does not fit the other four. We start from your words.",
    ),
}


class SlotUpdate(BaseModel):
    slot: SlotName
    value: str
    quote: str


class NextQuestion(BaseModel):
    asks: SlotName
    text: str
    choices: list[str] = Field(default_factory=list)


@dataclass
class Applied:
    card: Card
    dropped: int


def apply_updates(card: Card, updates: list[SlotUpdate], text: str) -> Applied:
    """Fill slots from the model's updates. One whose quote is not in the person's
    words, or that has no value, is dropped and counted."""
    slots = dict(card.slots)
    dropped = 0
    for update in updates:
        value = update.value.strip()[:MAX_VALUE]
        quote = update.quote.strip()[:MAX_QUOTE]
        if not value or not quote_is_in(quote, text):
            dropped += 1
            continue
        slots[update.slot] = Slot(value=value, basis="told", quote=quote)
    return Applied(card.model_copy(update={"slots": slots}), dropped)


def with_facts(card: Card, facts: list[Fact]) -> Card:
    """Attach the lookup's facts. When the person has not said what they do, a role
    or employer the lookup trusts stands in for it, marked with the lookup's basis."""
    card = card.model_copy(update={"facts": facts[:12]})
    if "situation" in card.slots:
        return card
    by_label = {f.label: f for f in facts if f.basis in _TRUSTED}
    title = next((by_label[label] for label in _FACT_TITLES if label in by_label), None)
    parts = [fact for fact in (title, by_label.get("Company")) if fact]
    if not parts:
        return card
    value = " at ".join(p.value for p in parts)[:MAX_VALUE]
    basis: Basis = "verified" if all(p.basis == "verified" for p in parts) else "likely"
    slots = {**card.slots, "situation": Slot(value=value, basis=basis, quote="")}
    return card.model_copy(update={"slots": slots})


def gaps(card: Card) -> list[str]:
    return [name for name in SLOTS if name not in card.slots]


def ready(card: Card) -> bool:
    """Who they are, what they want, which field, and for a job search where: enough for a plan."""
    slots = card.slots
    return all(name in slots and slots[name].basis in _TRUSTED for name in essentials(card))


# A field question that is really about clients would store the answer under the wrong slot.
_OFF_TOPIC_FIELD = re.compile(r"\b(clients?|customers?|buyers?|audience)\b", re.IGNORECASE)


def valid_question(question: NextQuestion | None, card: Card) -> NextQuestion | None:
    """The model's question when it targets an open gap not asked before and says
    nothing it must not. Otherwise None."""
    if question is None:
        return None
    text = question.text.strip()
    if not text or len(text) > MAX_QUESTION_CHARS or "?" not in text:
        return None
    if (
        question.asks not in essentials(card)
        or question.asks in card.asked
        or question.asks in card.slots
    ):
        return None
    choices = [c.strip() for c in question.choices if c.strip()]
    if len(choices) > MAX_CHOICES or any(len(c) > MAX_CHOICE_CHARS for c in choices):
        return None
    if _BANNED.search(text) or any(_BANNED.search(c) for c in choices):
        return None
    if question.asks == "field" and _OFF_TOPIC_FIELD.search(text):
        return None
    return NextQuestion(asks=question.asks, text=text, choices=choices)


def template_question(card: Card) -> NextQuestion | None:
    """A plain question for the first essential gap not yet asked about, or None."""
    for name in gaps(card):
        if name in essentials(card) and name not in card.asked:
            text, choices = TEMPLATES[name]
            return NextQuestion(asks=name, text=text, choices=choices)  # type: ignore[arg-type]
    return None


def options_for(path: Path | None) -> list[dict[str, str]]:
    """Two or three paths with a plain reason each, the model's guess first."""
    order: list[str] = [path.journey] if path else []
    order += [j for j in ("job_seeker", "founder", "meet_people", "explore") if j not in order]
    out: list[dict[str, str]] = []
    for journey in order[:3]:
        label, reason = OPTION_REASONS[journey]
        if path and journey == path.journey and path.reason:
            reason = path.reason
        if path and journey == path.journey == "general" and path.label:
            label = path.label
        out.append({"journey": journey, "label": label, "reason": reason})
    return out


def ending(card: Card, *, clear: bool) -> str:
    """How a finished intake ends: confident, assumed or options."""
    path = card.path
    wants = "goal" in card.slots
    if path is None or not clear or not wants or path.confidence == "low":
        return "options"
    if ready(card) and path.confidence == "high":
        return "confident"
    return "assumed"
