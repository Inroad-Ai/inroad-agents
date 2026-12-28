from __future__ import annotations

import uuid
from typing import Any


class FakeSourcing:
    web_results: list[dict[str, Any]] = [
        {"url": "https://shop.example/artists", "title": "Sell with us", "description": "Pitch"}
    ]

    async def web_search(self, query: str, max_results: int = 8) -> dict[str, Any]:
        self.searched = [*getattr(self, "searched", []), query]
        return {"results": self.web_results, "unavailable": False}

    async def read_page(self, url: str) -> dict[str, Any]:
        self.read = [*getattr(self, "read", []), url]
        return {
            "url": url,
            "title": "Sell with us",
            "text": "Send ten images to buying.",
            "outcome": "read",
        }

    def __init__(self) -> None:
        self.jobs: list[dict[str, Any]] = [
            {
                "domain": "acme.example",
                "title": "Senior Backend Engineer",
                "source_url": "https://boards.example/acme/1",
                "country": "GB",
                "workplace_type": "remote",
            },
            {
                "domain": "saved.example",
                "title": "Backend Engineer",
                "source_url": "https://boards.example/saved/1",
                "country": "GB",
                "workplace_type": None,
            },
        ]
        self.companies: list[dict[str, Any]] = [
            {
                "domain": "fintechzz.example",
                "name": "Fintechzz",
                "industry": "Payments",
                "country": "GB",
                "open_jobs": 2,
                "sources": ["yc"],
            },
        ]

    async def search_jobs(self, **kwargs: Any) -> list[dict[str, Any]]:
        return list(self.jobs)

    async def search_companies(self, **kwargs: Any) -> list[dict[str, Any]]:
        return list(self.companies)

    async def company(self, domain: str) -> dict[str, Any] | None:
        return {"domain": domain, "names": ["Acme"]} if domain == "acme.example" else None


class FakeApi:
    def __init__(self, goal_id: uuid.UUID) -> None:
        self.goal_id = goal_id
        self.saved: list[dict[str, Any]] = []
        self.finished: list[tuple[str, str]] = []
        self.created_goals: list[dict[str, Any]] = []
        self.updated_goals: list[dict[str, Any]] = []
        self.updated_preferences: list[dict[str, Any]] = []
        self.updated_details: list[dict[str, Any]] = []
        self.looked_up: list[str | None] = []
        self.accepted_details: list[list[str]] = []
        self.found: dict[str, Any] = {"status": "ready", "suggestions": []}

    async def context(self, user_id: uuid.UUID) -> dict[str, Any]:
        return {
            "profile": {"target_roles": ["Backend Engineer"], "skills": ["Python"]},
            "goals": [
                {
                    "id": str(self.goal_id),
                    "journey": "job_seeker",
                    "title": "Backend job",
                    "intent": {"target_roles": ["Backend Engineer"], "skills": ["Python"]},
                    "intent_version": 1,
                    "status": "active",
                    "priority": 1,
                }
            ],
            "saved_companies": [
                {
                    "domain": "saved.example",
                    "name": None,
                    "stage": "researched",
                    "goal_id": str(self.goal_id),
                }
            ],
        }

    async def llm_choice(self, user_id: uuid.UUID, purpose: str) -> dict[str, Any]:
        return {"source": "platform"}

    async def save_matches(
        self,
        user_id: uuid.UUID,
        goal_id: Any,
        matches: list[dict[str, Any]],
        run_id: uuid.UUID | None,
    ) -> list[str]:
        self.saved.extend(matches)
        return [str(uuid.uuid4()) for _ in matches]

    async def finish_run(
        self, run_id: uuid.UUID, user_id: uuid.UUID, status: str, error_code: str | None = None
    ) -> None:
        self.finished.append((str(run_id), status))

    async def update_goal(
        self,
        user_id: uuid.UUID,
        goal_id: str,
        *,
        title: str | None = None,
        target_roles: list[str] | None = None,
        status: str | None = None,
    ) -> dict[str, Any]:
        change = {"goal_id": goal_id, "title": title, "target_roles": target_roles}
        self.updated_goals.append({**change, "status": status} if status else change)
        return {"title": title or "Backend job"}

    async def update_search_preferences(
        self, user_id: uuid.UUID, changes: dict[str, Any]
    ) -> dict[str, Any]:
        self.updated_preferences.append(changes)
        return changes

    async def update_profile_details(
        self, user_id: uuid.UUID, changes: dict[str, Any]
    ) -> dict[str, Any]:
        self.updated_details.append(changes)
        return changes

    async def look_up_profile(self, user_id: uuid.UUID, url: str | None) -> dict[str, Any]:
        self.looked_up.append(url)
        return self.found

    async def accept_profile_details(self, user_id: uuid.UUID, ids: list[str]) -> None:
        self.accepted_details.append(ids)

    async def create_goal(
        self, user_id: uuid.UUID, *, journey: str, title: str, intent: dict[str, Any]
    ) -> dict[str, Any]:
        self.created_goals.append({"journey": journey, "title": title, "intent": intent})
        return {"title": title}
