"""The fixed catalogue. The planner may only choose from these."""

from __future__ import annotations

from app.agents.company_scout.agent import AGENT as COMPANY_SCOUT
from app.agents.customer_scout.agent import AGENT as CUSTOMER_SCOUT
from app.agents.fit_judge.agent import AGENT as FIT_JUDGE
from app.agents.founder_stages.agent import (
    BUYER_PICKER,
    CUSTOMER_SEARCH,
    EMAIL_FINDER,
    FOUNDER_SAVER,
)
from app.agents.industry_map.agent import AGENT as INDUSTRY_MAP
from app.agents.job_search.agent import JOB_SAVER, JOB_SEARCH
from app.agents.match_saver.agent import AGENT as MATCH_SAVER
from app.agents.outreach_handoff.agent import AGENT as OUTREACH_HANDOFF
from app.agents.people_search.agent import AGENT as PEOPLE_SEARCH
from app.agents.role_scout.agent import AGENT as ROLE_SCOUT
from app.agents.session.agent import AGENT as RESEARCH_SESSION
from app.catalog.base import SubAgent

# Stages of a journey's own search: the playbooks plan them, never the model.
HANDOFF_ONLY = (
    CUSTOMER_SEARCH,
    BUYER_PICKER,
    EMAIL_FINDER,
    FOUNDER_SAVER,
    JOB_SEARCH,
    JOB_SAVER,
    PEOPLE_SEARCH,
    INDUSTRY_MAP,
    OUTREACH_HANDOFF,
)
CATALOG: dict[str, SubAgent] = {
    a.name: a
    for a in (
        ROLE_SCOUT,
        COMPANY_SCOUT,
        CUSTOMER_SCOUT,
        FIT_JUDGE,
        MATCH_SAVER,
        RESEARCH_SESSION,
        *HANDOFF_ONLY,
    )
}


def describe() -> str:
    return "\n".join(
        f"- {a.name}: {a.description}"
        for a in CATALOG.values()
        if a not in HANDOFF_ONLY and a is not RESEARCH_SESSION
    )
