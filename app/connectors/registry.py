"""Every tool an agent may call, by name. Each agent gets an allow-list; the
planner and the Concierge only ever see the specs on it."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable
from typing import Any

from app.connectors.base import ToolSpec

ToolFn = Callable[..., Awaitable[Any]]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, tuple[ToolSpec, ToolFn]] = {}

    def register(self, spec: ToolSpec, fn: ToolFn) -> None:
        if spec.name in self._tools:
            raise ValueError(f"tool {spec.name!r} is already registered")
        self._tools[spec.name] = (spec, fn)

    def get(self, name: str) -> tuple[ToolSpec, ToolFn]:
        return self._tools[name]

    def specs(self, allowed: Iterable[str]) -> list[ToolSpec]:
        return [self._tools[name][0] for name in allowed if name in self._tools]
