"""Estimated cost of one model call from the price list in prices.json (US
dollars per million tokens). Worked out when the row is saved, so a later price
change never rewrites old rows. A model missing from the list has no cost, and
calls on a person's own key have no cost for us."""

from __future__ import annotations

import json
from decimal import Decimal
from functools import cache
from pathlib import Path

_PRICES = Path(__file__).resolve().parent / "prices.json"
_MILLION = Decimal(1_000_000)


@cache
def _price_list() -> dict[str, dict[str, Decimal]]:
    raw = json.loads(_PRICES.read_text())
    return {
        model: {part: Decimal(str(value)) for part, value in parts.items()}
        for model, parts in raw["models"].items()
    }


def cost_usd(
    provider: str | None,
    model: str | None,
    key_source: str | None,
    *,
    input_tokens: int | None,
    output_tokens: int | None,
    cached_tokens: int | None,
) -> Decimal | None:
    if key_source != "platform" or not provider or not model:
        return None
    prices = _price_list().get(f"{provider}:{model}")
    if prices is None:
        return None
    cached = cached_tokens or 0
    fresh = max((input_tokens or 0) - cached, 0)
    total = (
        fresh * prices["input"]
        + cached * prices.get("cached_input", prices["input"])
        + (output_tokens or 0) * prices["output"]
    )
    return (total / _MILLION).quantize(Decimal("0.000001"))
