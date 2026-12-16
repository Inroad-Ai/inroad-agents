"""Industry Mapper: a short primer on an industry, written only from the
companies, roles and funding our data holds for it. It is a read, shown as
one; every number on the page is counted, not written."""

from __future__ import annotations

import json
from typing import Any

from app.llm.factory import build_chat_model
from app.llm.output import text_of
from app.llm.registry import ModelChoice
from app.prompts.loader import load_prompt

MAX_PRIMER_CHARS = 900


async def primer(choice: ModelChoice, data: dict[str, Any]) -> str:
    prompt = load_prompt(
        "industry_mapper",
        industry=data["industry"][:100],
        facts=json.dumps({k: data[k] for k in ("sub_areas", "roles", "companies", "movement")})[
            :12000
        ],
    )
    answer = await build_chat_model(choice).ainvoke(prompt.text)
    return text_of(answer).strip()[:MAX_PRIMER_CHARS]
