"""A user's capability on its way through the job queue."""

from __future__ import annotations


class Capability(str):
    """arq logs every job's arguments with repr(), so this one prints masked."""

    def __repr__(self) -> str:
        return "'<capability>'"

    @classmethod
    def wrap(cls, token: str | None) -> Capability | None:
        return None if token is None else cls(token)
