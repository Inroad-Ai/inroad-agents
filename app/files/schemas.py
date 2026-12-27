from __future__ import annotations

import uuid
from typing import Annotated

from pydantic import BaseModel, Field

# A picture inroad-api already made small, as base64.
Image = Annotated[str, Field(min_length=4, max_length=8_000_000, pattern=r"^[A-Za-z0-9+/]+=*$")]


class ReadImagesIn(BaseModel):
    user_id: uuid.UUID
    images: list[Image] = Field(min_length=1, max_length=8)
    capability: str | None = Field(default=None, max_length=100)


class ReadImagesOut(BaseModel):
    text: str
