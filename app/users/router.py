from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Request, Response, status
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.checkpointer import get_checkpointer
from app.core.database import get_db
from app.core.security.dependencies import caller_for
from app.core.security.service_auth import ServiceScope
from app.users import service

router = APIRouter(prefix="/v1/users", tags=["users"])


@router.delete(
    "/{user_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(caller_for(ServiceScope.USERS_DELETE))],
)
async def erase_user(
    user_id: uuid.UUID,
    request: Request,
    db: AsyncSession = Depends(get_db),
    saver: AsyncPostgresSaver = Depends(get_checkpointer),
) -> Response:
    await service.erase(db, saver, user_id, getattr(request.app.state, "redis", None))
    return Response(status_code=status.HTTP_204_NO_CONTENT)
