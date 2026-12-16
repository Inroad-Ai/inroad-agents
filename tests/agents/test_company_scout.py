"""Hiring is judged from a job index that may be thin; when no company in the
field shows as hiring, the scout keeps the field and place and says it widened."""

from __future__ import annotations

import uuid
from typing import Any

from app.agents.company_scout.agent import Brief, run
from app.catalog.base import MissionContext


class _Sourcing:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def search_companies(self, **kwargs: Any) -> list[dict[str, Any]]:
        self.calls.append(kwargs)
        if kwargs["hiring"]:
            return []
        return [
            {
                "domain": "clinic.example",
                "name": "Clinic",
                "industry": "Healthcare",
                "country": "DE",
            }
        ]


def _ctx(sourcing: _Sourcing) -> MissionContext:
    return MissionContext(
        user_id=uuid.uuid4(),
        goal={},
        profile={},
        saved_domains=frozenset(),
        sourcing=sourcing,  # type: ignore[arg-type]
        api=None,  # type: ignore[arg-type]
    )


async def test_no_hiring_company_widens_to_the_field_and_says_so():
    sourcing = _Sourcing()
    result = await run(_ctx(sourcing), Brief(query="healthcare", country="DE", hiring=True), [])

    assert [i["domain"] for i in result.items] == ["clinic.example"]
    assert [c["hiring"] for c in sourcing.calls] == [True, False]
    assert all(c["country"] == "DE" for c in sourcing.calls)  # the place is kept
    assert "not shown as hiring" in result.summary
