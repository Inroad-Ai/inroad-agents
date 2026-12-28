"""Reads pictures into text, once: the pictures are dropped and only the text is kept."""

from __future__ import annotations

import asyncio

from langchain_core.messages import HumanMessage

from app.llm.factory import build_chat_model
from app.llm.output import text_of
from app.llm.registry import ModelChoice
from app.prompts.loader import load_prompt

# Under inroad-api's own limit for this call, so it hears why instead of giving up.
TIMEOUT_SECONDS = 80


async def read(choice: ModelChoice, images: list[str]) -> str:
    """The text of base64 JPEGs, in order."""
    message = HumanMessage(
        content=[
            {"type": "text", "text": load_prompt("image_reader").text},
            *({"type": "image", "base64": i, "mime_type": "image/jpeg"} for i in images),
        ]
    )
    model = build_chat_model(choice)
    return text_of(await asyncio.wait_for(model.ainvoke([message]), TIMEOUT_SECONDS)).strip()
