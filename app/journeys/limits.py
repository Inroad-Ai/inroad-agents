"""What IntroLee does not do, and what it says instead. The model only names the kind of help
a goal needs; this list decides whether we give it. Taking a line out here is how a kind of
help becomes served."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Need = Literal[
    "find",
    "visa_application",
    "legal_advice",
    "medical_advice",
    "money_advice",
    "teaching",
    "doing_the_work",
    "buying_or_booking",
    "private_person",
    "harm",
]


@dataclass(frozen=True)
class Limit:
    say: str
    # Whether public pages that may still help are looked for. No people search runs and
    # nobody is written to on a goal we do not serve.
    research: bool = True


LIMITS: dict[str, Limit] = {
    "visa_application": Limit(
        "We can't prepare or file a visa application yet. We can look for the official steps "
        "and for employers or advisers who help with it."
    ),
    "legal_advice": Limit(
        "We can't give legal advice. We can look for official guidance and for lawyers who "
        "handle this."
    ),
    "medical_advice": Limit(
        "We can't give medical advice. Please ask a doctor. We can look for official health "
        "pages and clinics."
    ),
    "money_advice": Limit(
        "We can't tell you where to put your money or how to file your taxes. We can look for "
        "official guidance and licensed advisers."
    ),
    "teaching": Limit(
        "We can't teach a subject or run a course yet. We can look for courses and for people "
        "who teach it."
    ),
    "doing_the_work": Limit(
        "We can't do this work for you yet. We can look for people and companies who do it."
    ),
    "buying_or_booking": Limit(
        "We can't buy or book things for you yet. We can look for where to do it."
    ),
    "private_person": Limit(
        "We can't look up a private person. We only find people through their public work.",
        research=False,
    ),
    "harm": Limit("We can't help with this goal.", research=False),
}
