"""The fixed catalogue. The planner may only choose from these."""

from __future__ import annotations

from app.agents.company_scout.agent import AGENT as COMPANY_SCOUT
from app.agents.customer_scout.agent import AGENT as CUSTOMER_SCOUT
from app.agents.fit_judge.agent import AGENT as FIT_JUDGE
from app.agents.match_saver.agent import AGENT as MATCH_SAVER
from app.agents.role_scout.agent import AGENT as ROLE_SCOUT
from app.catalog.base import SubAgent

CATALOG: dict[str, SubAgent] = {
    a.name: a for a in (ROLE_SCOUT, COMPANY_SCOUT, CUSTOMER_SCOUT, FIT_JUDGE, MATCH_SAVER)
}


def describe() -> str:
    return "\n".join(f"- {a.name}: {a.description}" for a in CATALOG.values())
