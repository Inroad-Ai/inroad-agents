from __future__ import annotations

import pytest

from app.connectors.base import ToolSpec
from app.connectors.registry import ToolRegistry


async def _noop() -> None:
    return None


def _spec(name: str) -> ToolSpec:
    return ToolSpec(name=name, label=f"Running {name}", access="read", cost_unit="none")


def test_duplicate_tool_rejected():
    registry = ToolRegistry()
    registry.register(_spec("company_search"), _noop)
    with pytest.raises(ValueError):
        registry.register(_spec("company_search"), _noop)


def test_get_unknown_tool_raises():
    with pytest.raises(KeyError):
        ToolRegistry().get("nope")


def test_specs_filters_by_allow_list():
    registry = ToolRegistry()
    for name in ("a", "b", "c"):
        registry.register(_spec(name), _noop)
    assert [s.name for s in registry.specs(["c", "a", "missing"])] == ["c", "a"]
