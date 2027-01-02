"""inroad-api's user-scoped tools, as typed calls. Scopes: tools:read / tools:write."""

from __future__ import annotations

import uuid
from typing import Any

from app.connectors.base import ConnectorUnavailable
from app.connectors.inroad_api.client import InroadApiClient
from app.observability.context import remember_identity

READ, WRITE = "tools:read", "tools:write"


READ_KEYS = "llm:keys"


class SendRefused(Exception):
    """inroad-api refused a send; `code` says why, in its own words, no user data."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _error_code(response: Any) -> str:
    try:
        return str((response.json().get("error") or {}).get("code") or "")[:60]
    except ValueError:
        return ""


class DraftRejected(Exception):
    """The message broke a rule; `reason` says which, so it can be written again."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class DraftRefused(Exception):
    """No message may be written to this person now. `message` is inroad-api's
    own wording for the person, `code` its reason."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(code)
        self.code = code
        self.message = message


class NotSupported(Exception):
    """This inroad-api has no such route yet: use what worked before."""


class InroadApi:
    """Every call carries the capability inroad-api minted for this turn or
    run; without it inroad-api acts for nobody."""

    def __init__(self, client: InroadApiClient, capability: str | None = None) -> None:
        self._client = client
        self._capability = capability

    def with_capability(self, capability: str | None) -> InroadApi:
        return InroadApi(self._client, capability)

    async def _json(self, method: str, path: str, *, scope: str, **kwargs: Any) -> Any:
        headers = {"X-Inroad-Capability": self._capability} if self._capability else None
        response = await self._client.request(method, path, scope=scope, headers=headers, **kwargs)
        if response.status_code >= 400:
            raise ConnectorUnavailable(
                f"inroad-api answered {response.status_code}",
                status=response.status_code,
                code=_error_code(response),
            )
        return response.json() if response.content else None

    async def context(self, user_id: uuid.UUID) -> dict[str, Any]:
        data = await self._json("GET", f"/internal/v1/users/{user_id}/context", scope=READ)
        # Name and email are only for the observability rows (app/observability). They
        # are taken out here, so no agent or prompt ever sees them.
        if isinstance(data, dict):
            remember_identity(user_id, data.pop("user", None))
        return data

    async def llm_choice(self, user_id: uuid.UUID, purpose: str) -> dict[str, Any]:
        return await self._json(
            "GET", f"/internal/v1/users/{user_id}/llm/{purpose}", scope=READ_KEYS
        )

    async def key_rejected(self, user_id: uuid.UUID, purpose: str) -> None:
        await self._json(
            "POST", f"/internal/v1/users/{user_id}/llm/{purpose}/rejected", scope=WRITE
        )

    async def create_goal(
        self, user_id: uuid.UUID, *, journey: str, title: str, intent: dict[str, Any]
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"/internal/v1/users/{user_id}/goals",
            scope=WRITE,
            json={"journey": journey, "title": title, "intent": intent},
        )

    async def update_goal(
        self,
        user_id: uuid.UUID,
        goal_id: uuid.UUID | str,
        *,
        title: str | None = None,
        target_roles: list[str] | None = None,
        status: str | None = None,
    ) -> dict[str, Any]:
        """Changes a goal the person already has; adds nothing."""
        wanted = {"title": title, "target_roles": target_roles, "status": status}
        body = {k: v for k, v in wanted.items() if v}
        return await self._json(
            "PATCH", f"/internal/v1/users/{user_id}/goals/{goal_id}", scope=WRITE, json=body
        )

    async def update_search_preferences(
        self, user_id: uuid.UUID, changes: dict[str, Any]
    ) -> dict[str, Any]:
        return await self._json(
            "PATCH",
            f"/internal/v1/users/{user_id}/search-preferences",
            scope=WRITE,
            json=changes,
            idempotent=True,
        )

    async def reorder_goals(self, user_id: uuid.UUID, goal_ids: list[str]) -> None:
        await self._json(
            "POST",
            f"/internal/v1/users/{user_id}/goals/order",
            scope=WRITE,
            json={"goal_ids": goal_ids},
            idempotent=True,
        )

    async def draft_today(
        self,
        user_id: uuid.UUID,
        goal_id: uuid.UUID | str,
        limit: int,
        domains: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Starts drafts for the goal's top Today items (only these companies,
        when given); they wait in Review."""
        payload: dict[str, Any] = {"limit": limit}
        if domains is not None:
            payload["domains"] = domains
        body = await self._json(
            "POST",
            f"/internal/v1/users/{user_id}/goals/{goal_id}/drafts",
            scope=WRITE,
            json=payload,
        )
        return list(body["started"])

    async def start_company_research(
        self, user_id: uuid.UUID, goal_id: uuid.UUID | str, domain: str
    ) -> dict[str, Any]:
        """Starts research on one company for the person's goal (any journey)."""
        result: dict[str, Any] = await self._json(
            "POST",
            f"/internal/v1/users/{user_id}/goals/{goal_id}/companies/research",
            scope=WRITE,
            json={"domain": domain},
        )
        return result

    async def company_research_progress(
        self, user_id: uuid.UUID, goal_id: uuid.UUID | str, domain: str
    ) -> dict[str, Any]:
        result: dict[str, Any] = await self._json(
            "GET",
            f"/internal/v1/users/{user_id}/goals/{goal_id}/companies/research",
            scope=READ,
            params={"domain": domain},
        )
        return result

    async def company_brief(
        self, user_id: uuid.UUID, goal_id: uuid.UUID | str, domain: str
    ) -> dict[str, Any]:
        """What research found, with sources, and who to contact."""
        result: dict[str, Any] = await self._json(
            "GET",
            f"/internal/v1/users/{user_id}/goals/{goal_id}/companies/brief",
            scope=READ,
            params={"domain": domain},
        )
        return result

    async def save_person_draft(
        self,
        user_id: uuid.UUID,
        goal_id: uuid.UUID | str,
        person_id: str,
        subject: str,
        body: str,
    ) -> None:
        """Keeps a message the person approved as a draft in Review; never sends."""
        await self._json(
            "POST",
            f"/internal/v1/users/{user_id}/goals/{goal_id}/people/{person_id}/drafts",
            scope=WRITE,
            json={"subject": subject, "body": body},
        )

    async def start_outreach_draft(
        self,
        user_id: uuid.UUID,
        goal_id: uuid.UUID | str,
        person_id: str,
        *,
        angle: str = "",
    ) -> dict[str, Any]:
        """Starts the first-message draft run inroad-api runs for the app itself, with its
        evidence checks. Nothing is sent. `angle` is what the person asked it to be about."""
        result: dict[str, Any] = await self._json(
            "POST",
            f"/internal/v1/users/{user_id}/goals/{goal_id}/people/{person_id}/outreach/0",
            scope=WRITE,
            json={"angle": angle},
        )
        return result

    async def outreach_draft_run(
        self,
        user_id: uuid.UUID,
        goal_id: uuid.UUID | str,
        person_id: str,
        run_id: str,
    ) -> dict[str, Any]:
        """The run's status, and its drafts once it has completed."""
        result: dict[str, Any] = await self._json(
            "GET",
            f"/internal/v1/users/{user_id}/goals/{goal_id}/people/{person_id}/outreach/runs/{run_id}",
            scope=READ,
        )
        return result

    async def _outreach(self, method: str, path: str, *, scope: str, **kwargs: Any) -> Any:
        headers = {"X-Inroad-Capability": self._capability} if self._capability else None
        response = await self._client.request(method, path, scope=scope, headers=headers, **kwargs)
        if response.status_code < 400:
            return response.json()
        if response.status_code >= 500:
            raise ConnectorUnavailable(
                f"inroad-api answered {response.status_code}", status=response.status_code
            )
        error = response.json().get("error") or {}
        code, message = str(error.get("code") or ""), str(error.get("message") or "")
        if response.status_code == 404 and code in ("", "http_error"):
            raise NotSupported(path)
        if code == "draft_rejected":
            raise DraftRejected(message)
        raise DraftRefused(code, message)

    def _person_path(self, user_id: Any, goal_id: Any, person_id: Any, step: int) -> str:
        return f"/internal/v1/users/{user_id}/goals/{goal_id}/people/{person_id}/outreach/{step}"

    async def outreach_brief(
        self,
        user_id: uuid.UUID,
        goal_id: Any,
        person_id: Any,
        sequence_index: int,
        angle: str = "",
    ) -> dict[str, Any]:
        """What the message may be written from. Holds the sender's background:
        used for this one message, never kept."""
        result: dict[str, Any] = await self._outreach(
            "GET",
            f"{self._person_path(user_id, goal_id, person_id, sequence_index)}/brief",
            scope=READ,
            params={"angle": angle} if angle else None,
        )
        return result

    async def submit_outreach(
        self,
        user_id: uuid.UUID,
        goal_id: Any,
        person_id: Any,
        sequence_index: int,
        **message: Any,
    ) -> dict[str, Any]:
        """Checked and saved by inroad-api; see DraftRejected and DraftRefused."""
        result: dict[str, Any] = await self._outreach(
            "POST",
            f"{self._person_path(user_id, goal_id, person_id, sequence_index)}/submit",
            scope=WRITE,
            json=message,
        )
        return result

    async def send_message(
        self,
        user_id: uuid.UUID,
        goal_id: uuid.UUID | str,
        person_id: str,
        *,
        sequence_index: int,
        subject: str,
        body: str,
    ) -> dict[str, Any]:
        """Sends this exact text from the person's Gmail. Irreversible: call it
        only after the person approved this text. A refusal raises SendRefused
        with inroad-api's code (gmail_not_connected, person_has_no_email, ...)."""
        headers = {"X-Inroad-Capability": self._capability} if self._capability else None
        response = await self._client.request(
            "POST",
            f"/internal/v1/users/{user_id}/goals/{goal_id}/people/{person_id}/send",
            scope=WRITE,
            headers=headers,
            json={"sequence_index": sequence_index, "subject": subject, "body": body},
        )
        if response.status_code in (409, 422, 429):
            code = (response.json().get("error") or {}).get("code") or "send_refused"
            raise SendRefused(str(code))
        if response.status_code >= 400:
            raise ConnectorUnavailable(
                f"inroad-api answered {response.status_code}", status=response.status_code
            )
        result: dict[str, Any] = response.json()
        return result

    async def quiet_threads(
        self, user_id: uuid.UUID, goal_id: uuid.UUID | str, days: int
    ) -> list[dict[str, Any]]:
        """Sent messages with no reply for `days`, with room for a follow-up."""
        body = await self._json(
            "GET",
            f"/internal/v1/users/{user_id}/goals/{goal_id}/quiet-threads",
            scope=READ,
            params={"days": days},
        )
        return list(body.get("items", []))

    async def fresh_contacts(
        self, user_id: uuid.UUID, goal_id: uuid.UUID | str, limit: int
    ) -> list[dict[str, Any]]:
        """Chosen contacts with an email and no message yet, best fit first."""
        body = await self._json(
            "GET",
            f"/internal/v1/users/{user_id}/goals/{goal_id}/fresh-contacts",
            scope=READ,
            params={"limit": limit},
        )
        return list(body.get("items", []))

    async def founder_brief_input(self, user_id: uuid.UUID, goal_id: Any) -> dict[str, Any]:
        """The product, customer types and latest customer search, with proof quotes."""
        result: dict[str, Any] = await self._json(
            "GET", f"/internal/v1/users/{user_id}/goals/{goal_id}/founder/brief-input", scope=READ
        )
        return result

    async def tailor_input(
        self, user_id: uuid.UUID, goal_id: Any, company_id: Any, role: str | None
    ) -> dict[str, Any]:
        """One role, the company and the resume's own words, without contact details."""
        result: dict[str, Any] = await self._json(
            "GET",
            f"/internal/v1/users/{user_id}/goals/{goal_id}/companies/{company_id}/tailor-input",
            scope=READ,
            params={"role": role} if role else None,
        )
        return result

    async def start_founder_stage(
        self, user_id: uuid.UUID, goal_id: Any, run_id: Any, stage: str
    ) -> None:
        await self._json(
            "POST",
            f"/internal/v1/users/{user_id}/goals/{goal_id}/founder/runs/{run_id}/stages/{stage}",
            scope=WRITE,
        )

    async def founder_stage(
        self, user_id: uuid.UUID, goal_id: Any, run_id: Any, stage: str
    ) -> dict[str, Any]:
        result: dict[str, Any] = await self._json(
            "GET",
            f"/internal/v1/users/{user_id}/goals/{goal_id}/founder/runs/{run_id}/stages/{stage}",
            scope=READ,
        )
        return result

    async def save_founder_result(
        self, user_id: uuid.UUID, goal_id: Any, run_id: Any
    ) -> dict[str, Any]:
        result: dict[str, Any] = await self._json(
            "POST",
            f"/internal/v1/users/{user_id}/goals/{goal_id}/founder/runs/{run_id}/result",
            scope=WRITE,
        )
        return result

    async def open_job_search_run(self, user_id: uuid.UUID, goal_id: Any) -> uuid.UUID:
        """A match run in inroad-api that agents works on itself, already handed off."""
        body = await self._json(
            "POST", f"/internal/v1/users/{user_id}/goals/{goal_id}/job-seeker/runs", scope=WRITE
        )
        return uuid.UUID(str(body["run_id"]))

    async def start_job_search_stage(
        self, user_id: uuid.UUID, goal_id: Any, run_id: Any, stage: str
    ) -> None:
        await self._json(
            "POST",
            f"/internal/v1/users/{user_id}/goals/{goal_id}/job-seeker/runs/{run_id}/stages/{stage}",
            scope=WRITE,
        )

    async def job_search_stage(
        self, user_id: uuid.UUID, goal_id: Any, run_id: Any, stage: str
    ) -> dict[str, Any]:
        result: dict[str, Any] = await self._json(
            "GET",
            f"/internal/v1/users/{user_id}/goals/{goal_id}/job-seeker/runs/{run_id}/stages/{stage}",
            scope=READ,
        )
        return result

    async def update_profile_details(
        self, user_id: uuid.UUID, changes: dict[str, Any]
    ) -> dict[str, Any]:
        """Profile details the person approved in chat."""
        result: dict[str, Any] = await self._json(
            "PATCH",
            f"/internal/v1/users/{user_id}/profile-details",
            scope=WRITE,
            json=changes,
            idempotent=True,
        )
        return result

    async def look_up_profile(self, user_id: uuid.UUID, url: str | None) -> dict[str, Any]:
        """What inroad-api found about the person, starting a lookup when there is none.
        With a url, that page is read too."""
        result: dict[str, Any] = await self._json(
            "POST",
            f"/internal/v1/users/{user_id}/profile-found",
            scope=WRITE,
            json={"url": url} if url else {},
            # A pasted site is read with a few of its pages and any resume it links.
            timeout=60.0 if url else None,
        )
        return result

    async def accept_profile_details(self, user_id: uuid.UUID, ids: list[str]) -> None:
        await self._json(
            "POST",
            f"/internal/v1/users/{user_id}/profile-found/decide",
            scope=WRITE,
            json={"accept": ids},
            idempotent=True,
        )

    async def request_research(
        self, user_id: uuid.UUID, goal_id: uuid.UUID | str, domains: list[str]
    ) -> list[str]:
        """Research for those of the goal's companies not researched or queued yet."""
        body = await self._json(
            "POST",
            f"/internal/v1/users/{user_id}/goals/{goal_id}/research",
            scope=WRITE,
            json={"domains": domains},
        )
        return list(body["queued"])

    async def find_people(
        self, user_id: uuid.UUID, goal_id: uuid.UUID | str, domains: list[str]
    ) -> list[dict[str, Any]]:
        """Looks people up with the user's own keys where a site named no one."""
        body = await self._json(
            "POST",
            f"/internal/v1/users/{user_id}/goals/{goal_id}/people",
            scope=WRITE,
            json={"domains": domains},
        )
        return list(body["items"])

    async def company_status(
        self, user_id: uuid.UUID, goal_id: uuid.UUID | str, domains: list[str]
    ) -> list[dict[str, Any]]:
        """Whether each company is researched yet and has someone to write to."""
        body = await self._json(
            "GET",
            f"/internal/v1/users/{user_id}/goals/{goal_id}/companies/status",
            scope=READ,
            params=[("domain", d) for d in domains],
        )
        return list(body["items"])

    async def workspace(
        self, user_id: uuid.UUID, goal_id: uuid.UUID | str, search: str = ""
    ) -> dict[str, Any]:
        """What the person has in this goal, with the ids `act` takes. No email address."""
        found: dict[str, Any] = await self._json(
            "GET",
            f"/internal/v1/users/{user_id}/goals/{goal_id}/workspace",
            scope=READ,
            params={"search": search} if search else None,
        )
        return found

    async def act(
        self, user_id: uuid.UUID, goal_id: uuid.UUID | str, action: dict[str, Any]
    ) -> None:
        """One change the person approved. Call it only after the card was approved."""
        await self._json(
            "POST",
            f"/internal/v1/users/{user_id}/goals/{goal_id}/actions",
            scope=WRITE,
            json=action,
        )

    async def save_matches(
        self,
        user_id: uuid.UUID,
        goal_id: uuid.UUID,
        matches: list[dict[str, Any]],
        run_id: uuid.UUID | None,
    ) -> list[str]:
        body = await self._json(
            "POST",
            f"/internal/v1/users/{user_id}/goals/{goal_id}/matches",
            scope=WRITE,
            json={"run_id": str(run_id) if run_id else None, "matches": matches},
            # Saving the same domain twice updates one row, so a retry is harmless.
            idempotent=True,
        )
        return list(body["company_ids"])

    async def finish_run(
        self, run_id: uuid.UUID, user_id: uuid.UUID, status: str, error_code: str | None = None
    ) -> None:
        await self._json(
            "POST",
            f"/internal/v1/runs/{run_id}/finish",
            scope=WRITE,
            json={"user_id": str(user_id), "status": status, "error_code": error_code},
            idempotent=True,
        )

    async def _open_run(
        self, path: str, words: dict[str, Any] | None = None, **params: Any
    ) -> uuid.UUID:
        sent = {"json": words} if words else {}
        body = await self._json("POST", path, scope=WRITE, params=params or None, **sent)
        return uuid.UUID(str(body["run_id"]))

    async def open_founder_run(self, user_id: uuid.UUID, goal_id: Any) -> uuid.UUID:
        """A customer search agents works on itself, already handed off."""
        return await self._open_run(f"/internal/v1/users/{user_id}/goals/{goal_id}/founder/runs")

    async def open_meet_people_run(
        self,
        user_id: uuid.UUID,
        goal_id: Any,
        *,
        find_more: bool = False,
        words: dict[str, Any] | None = None,
    ) -> uuid.UUID:
        """`words` (who, why, where) on a general goal; a meet people goal has its own."""
        return await self._open_run(
            f"/internal/v1/users/{user_id}/goals/{goal_id}/meet-people/runs",
            words,
            **({"find_more": "true"} if find_more else {}),
        )

    def _meet_stage(self, user_id: Any, goal_id: Any, run_id: Any) -> str:
        return (
            f"/internal/v1/users/{user_id}/goals/{goal_id}/meet-people/runs/{run_id}/stages/search"
        )

    async def start_meet_people_stage(self, user_id: uuid.UUID, goal_id: Any, run_id: Any) -> None:
        await self._json("POST", self._meet_stage(user_id, goal_id, run_id), scope=WRITE)

    async def meet_people_stage(
        self, user_id: uuid.UUID, goal_id: Any, run_id: Any
    ) -> dict[str, Any]:
        result: dict[str, Any] = await self._json(
            "GET", self._meet_stage(user_id, goal_id, run_id), scope=READ
        )
        return result

    async def found_people(
        self, user_id: uuid.UUID, goal_id: Any, people: list[dict[str, Any]]
    ) -> int:
        """People a research session read about, saved to the goal; returns how many were new."""
        body = await self._json(
            "POST",
            f"/internal/v1/users/{user_id}/goals/{goal_id}/people-found",
            scope=WRITE,
            json={"people": people},
            idempotent=True,
        )
        return int(body["saved"])

    async def goal_results(self, user_id: uuid.UUID, goal_id: Any) -> dict[str, Any]:
        """The goal's latest search and what it found; never an email address."""
        result: dict[str, Any] = await self._json(
            "GET", f"/internal/v1/users/{user_id}/goals/{goal_id}/results", scope=READ
        )
        return result
