"""Long-term memory: facts proposed by the Concierge are stored only once the
person confirms them; a confirmed fact replaces an older one on the same key."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.memory import repository


async def recall(db: AsyncSession, *, user_id: uuid.UUID) -> list[dict[str, Any]]:
    return [
        {
            "id": str(f.id),
            "section": f.section,
            "key": f.key,
            "value": f.value,
            "source": f.source_kind,
        }
        for f in await repository.confirmed(db, user_id=user_id)
    ]
