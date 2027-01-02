"""Ask's tools over what the person already has in Introlee: read a goal's workspace, and
propose changes to it. A change names stored records only, its card is written from those
records, and inroad-api makes it through the same service as the app's own button."""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field

from app.connectors.base import ConnectorUnavailable
from app.streaming.events import BlockEvent

if TYPE_CHECKING:
    from app.agents.concierge.tools import TurnDeps

CompanyStage = Literal["researched", "contacted", "responded", "interviewing", "closed", "rejected"]
PersonStage = Literal["found", "contacted", "replied", "closed"]
Outcome = Literal["bounced", "wrong_person", "no_reply", "clear"]
Rating = Literal["up", "down", "clear"]
Today = Literal["done", "snooze", "put_back"]
LeaveOutReason = Literal[
    "too_big", "chain", "agency", "competitor", "government", "already_customer", "wrong_kind",
    "wrong_place", "other",
]  # fmt: skip
# The words the app shows for each stage.
_STAGE = {
    "researched": "Researched",
    "contacted": "Contacted",
    "responded": "Answered",
    "interviewing": "Interview",
    "closed": "Closed",
    "rejected": "Not moving forward",
    "found": "Found",
    "replied": "Replied",
}
_OUTCOME = {
    "bounced": "their address bounced",
    "wrong_person": "the wrong person",
    "no_reply": "no reply",
}
MAX_PER_CARD = 25
MAX_SAVED_PER_CARD = 10
_HOST = re.compile(r"(?=.{4,253}$)([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,}")

LOOK_FIRST = (
    "Not in this goal's workspace. Call get_workspace, with the name as search if the list is "
    "long, and use the ids it returns. If two could be meant, ask which."
)

# Why inroad-api did not make an approved change, in the person's terms.
REFUSALS = {
    "scheduled_email_not_found": "That email is no longer waiting. Check your Gmail Sent folder.",
    "do_not_contact_not_found": "That was not on your do-not-contact list.",
    "invalid_do_not_contact": "That is not a full email address or a domain like example.com.",
    "company_not_found": "That company is no longer saved to this goal.",
    "person_not_found": "That person is no longer on this goal.",
    "goal_not_found": "That goal is gone.",
    "not_for_this_goal": "This kind of goal does not have that.",
    "note_full": "The notes on that company are full.",
    "left_out_full": (
        "You have left out as many companies as Introlee can keep. Put some back first."
    ),
}


class CompanyToSave(BaseModel):
    domain: str = Field(description="The company's own website, such as acme.com")
    role: str = Field(default="", description="The open role it is saved for, if any")
    role_url: str = Field(default="", description="That posting's exact address, if any")


def _names(rows: list[dict[str, Any]]) -> str:
    return ", ".join(str(r["name"]) for r in rows)


def _which(rows: list[dict[str, Any]]) -> str:
    """Under a title that already names the only one: its address or employer."""
    one = rows[0] if len(rows) == 1 else {}
    return str(one.get("domain") or one.get("org") or _names(rows))


def _who(rows: list[dict[str, Any]], many: str) -> str:
    return str(rows[0]["name"]) if len(rows) == 1 else f"{len(rows)} {many}"


def _host(address: str) -> str | None:
    """The bare domain of an address or domain, else None."""
    raw = address.strip().lower()
    host = urlsplit(raw if "://" in raw else f"https://{raw}").hostname or ""
    host = host.removeprefix("www.")
    return host if _HOST.fullmatch(host) else None


def _written_in(domain: str, texts: list[str]) -> bool:
    """The domain, or a page under it, is in these texts; part of a longer one is not."""
    whole = re.compile(rf"(?<![\w-]){re.escape(domain)}(?![\w-]|\.\w)", re.IGNORECASE)
    return any(whole.search(text) for text in texts)


def workspace_tools(
    d: TurnDeps,
    ask_approval: Callable[[str, dict[str, Any], str, str], Awaitable[str]],
    goal_for: Callable[[str | None], str | None],
    read: list[str],
) -> list[Callable[..., Awaitable[str]]]:
    # What this turn has seen of each goal, by kind and id.
    known: dict[tuple[str, str, str], dict[str, Any]] = {}
    if d.viewing and (open_goal := goal_for(None)):
        known[(open_goal, d.viewing["kind"], str(d.viewing["id"]))] = d.viewing

    async def load(goal_id: str, search: str = "") -> dict[str, Any]:
        found: dict[str, Any] = await d.tools.api.workspace(d.user_id, goal_id, search)
        for kind, rows, key in (
            ("company", "companies", "id"),
            ("person", "people", "id"),
            ("email", "scheduled", "id"),
            ("draft", "drafts", "person_id"),
        ):
            for row in found.get(rows, []):
                known[(goal_id, kind, str(row[key]))] = row
        return found

    async def picked(goal_id: str, kind: str, ids: list[str]) -> list[dict[str, Any]] | None:
        """The stored records these ids name, or None when any of them is unknown."""
        wanted = [(goal_id, kind, i.strip()) for i in dict.fromkeys(ids)][:MAX_PER_CARD]
        if any(key not in known for key in wanted):
            await load(goal_id)
        if not wanted or any(key not in known for key in wanted):
            return None
        return [known[key] for key in wanted]

    def journey_of(goal_id: str) -> str:
        return str((d.pack.goal(goal_id) or {}).get("journey"))

    async def propose(
        goal_id: str, actions: list[dict[str, Any]], title: str, detail: str, done: str
    ) -> str:
        payload = {"goal_id": goal_id, "actions": actions, "done": done}
        return await ask_approval("workspace_change", payload, title[:200], detail[:900])

    async def get_workspace(goal_id: str | None = None, search: str = "") -> str:
        """What the person has in a goal now, with the ids the change tools need: saved
        companies and their stage and notes, people, a founder's found customers, Today,
        messages waiting in Review, scheduled emails and the do-not-contact list. Use it
        before any change, and for "what is waiting", "who have I contacted", "what do I
        do today". When they name one company or person, put that name in search: it says
        when more than one fits. When they name several, look each one up on its own."""
        gid = goal_for(goal_id)
        if gid is None:
            return "The person has no active goal."
        async with d.emitter.tool("get_workspace", "Looking at your workspace", search) as tool:
            name = search.strip()[:100]
            found = await load(gid, name)
            missed = bool(name) and not (
                found["companies"] or found["people"] or found.get("customers")
            )
            if missed:
                found, name = await load(gid), ""
            tool.done(f"{len(found['companies'])} companies, {len(found['people'])} people")
        # Whole records only, never cut in half; a message's text is shown on its own card.
        shown = {**found, "goal_id": gid}
        shown["drafts"] = [{**r, "body": None} for r in found.get("drafts", [])]
        shown["companies"] = [
            {**r, "notes": (r.get("notes") or "")[:200]} for r in found.get("companies", [])
        ]
        slim = {
            k: [{f: v for f, v in row.items() if v not in (None, "", False)} for row in rows]
            if isinstance(rows, list)
            else rows
            for k, rows in shown.items()
            if rows
        }
        if missed:
            slim["search_note"] = (
                f"Nothing is named {search.strip()[:100]!r}, so this is the whole goal. Go on only "
                "if one of these is clearly what they mean; else ask."
            )
        # Said by the lookup itself: left to the prompt, one of two was sometimes picked.
        for matches in (found["companies"], found["people"], found.get("customers", [])):
            # "Bo" is Bo Reyes, not everyone at acmerobotics.example.
            word = f" {name}".casefold()
            rows = [r for r in matches if word in f" {r['name']}".casefold()] or matches
            if name and len(rows) > 1:
                slim["ask_first"] = (
                    f"{len(rows)} match this search: {_names(rows[:6])}. If they named one, "
                    "propose no change yet: ask which of these they mean."
                )
                break
        return json.dumps(slim, default=str)

    async def propose_company_changes(
        company_ids: list[str],
        stage: CompanyStage | None = None,
        rating: Rating | None = None,
        note: str = "",
        today: Today | None = None,
        snooze_days: int = 3,
        goal_id: str | None = None,
    ) -> str:
        """Change companies saved to a job search: move them to a stage, rate them (up: more
        like this, down: not for me), add a note, or finish, snooze (1 to 30 days) or put
        back their item on Today. Ids come from get_workspace. Send only what they asked
        for; several companies and changes go in one call. Stage closed is the person closing
        it; rejected is the company turning them down."""
        gid = goal_for(goal_id)
        if gid is None or journey_of(gid) != "job_seeker":
            return "Only a job search goal has company stages, ratings, notes and Today."
        rows = await picked(gid, "company", company_ids)
        if rows is None:
            return LOOK_FIRST
        ids = [str(r["id"]) for r in rows]
        actions: list[dict[str, Any]] = []
        lines: list[str] = []
        if stage:
            if all(r.get("stage") == stage for r in rows):
                return f"{_names(rows)}: already {_STAGE[stage]}."
            actions.append({"do": "move_companies", "company_ids": ids, "stage": stage})
            lines.append(f"Move {_who(rows, 'companies')} to {_STAGE[stage]}")
        if rating:
            verdict = None if rating == "clear" else rating
            actions.append({"do": "rate_companies", "company_ids": ids, "verdict": verdict})
            words = {"up": "good fit", "down": "not for you", "clear": "not rated"}[rating]
            lines.append(f"Mark {_who(rows, 'companies')} as {words}")
        if text := note.strip()[:1000]:
            actions += [{"do": "note_company", "company_id": i, "note": text} for i in ids]
            lines.append(f'Add a note to {_who(rows, "companies")}: "{text[:200]}"')
        if today:
            queue = (await load(gid)).get("today", [])
            items = [
                {"kind": t["kind"], "company_id": str(t["company_id"])}
                for t in queue
                if str(t["company_id"]) in ids
            ]
            if today == "put_back":
                # What was finished is no longer listed, so every kind is put back.
                kinds = ("reply", "interview", "follow_up", "reach_out")
                items = [{"kind": k, "company_id": i} for i in ids for k in kinds]
            if not items:
                return f"{_names(rows)}: nothing on Today for that."
            change: dict[str, Any] = {"do": "today", "items": items[:MAX_PER_CARD]}
            if today == "snooze":
                change["snooze_days"] = days = min(max(snooze_days, 1), 30)
                lines.append(f"Hide {_who(rows, 'companies')} from Today for {days} days")
            else:
                change["undo"] = today == "put_back"
                verb = "Put back on Today:" if change["undo"] else "Mark done on Today:"
                lines.append(f"{verb} {_who(rows, 'companies')}")
            actions.append(change)
        if not actions:
            return "Say what changes: a stage, a rating, a note or Today."
        detail = "; ".join(lines[1:] + [_which(rows)])
        return await propose(gid, actions, lines[0], detail, f"Done for {_names(rows)}.")

    async def propose_people_changes(
        person_ids: list[str],
        stage: PersonStage | None = None,
        outcome: Outcome | None = None,
        not_now: bool | None = None,
        ask_again_on: str = "",
        goal_id: str | None = None,
    ) -> str:
        """Change people in a goal: move them to a stage, record what came of writing to
        them (clear removes it), or, for a meet people goal, set not_now so nobody writes to
        them (false undoes it; ask_again_on is an optional YYYY-MM-DD). Ids come from
        get_workspace. This never sends anything."""
        gid = goal_for(goal_id)
        if gid is None:
            return "The person has no active goal."
        if not_now is not None and journey_of(gid) != "meet_people":
            return "Only a meet people goal has not now. Use a stage or an outcome instead."
        rows = await picked(gid, "person", person_ids)
        if rows is None:
            return LOOK_FIRST
        ids, who = [str(r["id"]) for r in rows], _who(rows, "people")
        actions: list[dict[str, Any]] = []
        lines: list[str] = []
        if stage:
            actions.append({"do": "move_people", "person_ids": ids, "stage": stage})
            lines.append(f"Move {who} to {_STAGE[stage]}")
        if outcome:
            value = None if outcome == "clear" else outcome
            actions.append({"do": "person_outcome", "person_ids": ids, "outcome": value})
            lines.append(
                f"Record for {who}: {_OUTCOME[outcome]}" if value else f"Clear the outcome of {who}"
            )
        if not_now is not None:
            pause: dict[str, Any] = {"do": "not_now", "person_ids": ids, "undo": not not_now}
            if ask_again_on and not_now:
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", ask_again_on):
                    return "ask_again_on is a date like 2027-03-01."
                pause["ask_again_on"] = ask_again_on
            actions.append(pause)
            until = f" until {ask_again_on}" if "ask_again_on" in pause else ""
            lines.append(f"Set {who} to not now{until}" if not_now else f"Undo not now for {who}")
        if not actions:
            return "Say what changes: a stage, an outcome or not now."
        detail = "; ".join(lines[1:] + [_which(rows)])
        return await propose(gid, actions, lines[0], detail, f"Done for {_names(rows)}.")

    async def propose_leave_out_customers(
        names: list[str],
        reason: LeaveOutReason = "other",
        put_back: bool = False,
        goal_id: str | None = None,
    ) -> str:
        """Leave companies out of a founder goal's customers, and out of later searches,
        because they are not a fit; or put_back ones left out before. Names as
        get_workspace gives them. An email still waiting to go to them is stopped."""
        gid = goal_for(goal_id)
        if gid is None or journey_of(gid) != "founder":
            return "Only a goal to find customers has these. For a job search, rate it down."
        customers = (await load(gid)).get("customers", [])
        by_name = {str(c["name"]).casefold(): c for c in customers}
        wanted = [n.strip() for n in names if n.strip()][:MAX_PER_CARD]
        rows = [by_name[n.casefold()] for n in wanted if n.casefold() in by_name]
        if put_back and customers:
            # One left out is not listed any more; its product is the search's.
            rows = [{"name": n, "product_id": customers[0]["product_id"]} for n in wanted]
        if not wanted or len(rows) < len(wanted):
            return LOOK_FIRST
        action = {
            "do": "leave_out_customers",
            "product_id": str(rows[0]["product_id"]),
            "names": [r["name"] for r in rows],
            "reason": reason,
            "undo": put_back,
        }
        verb = "Put back" if put_back else "Leave out"
        detail = _names(rows) + ("" if put_back else ". Later searches skip them too.")
        return await propose(
            gid, [action], f"{verb} {_who(rows, 'customers')}", detail, f"{verb}: {_names(rows)}."
        )

    async def propose_do_not_contact(value: str, remove: bool = False) -> str:
        """Add an email address or a whole company domain to the person's do-not-contact
        list, or remove one. Use the address or domain they gave, or a company's domain."""
        gid = goal_for(None)
        if gid is None:
            return "The person has no active goal."
        entry = value.strip().lower()
        kind = "email" if "@" in entry.strip("@") else "domain"
        if kind == "domain":
            entry = _host(entry.strip("@")) or ""
        if not entry:
            return "Give a full email address or a domain like example.com."
        action = {"do": "unblock" if remove else "block", "kind": kind, "value": entry}
        if remove:
            title, detail = f"Allow messages to {entry} again", "Removes it from do not contact."
        else:
            title = f"Never contact {entry}"
            detail = "Introlee will refuse to send to it, from any of your goals."
        return await propose(gid, [action], title, detail, f"Done: {title.lower()}.")

    async def propose_cancel_emails(email_ids: list[str]) -> str:
        """Stop scheduled emails before they go. Ids are those under `scheduled` in
        get_workspace. The message stays in Review."""
        gid = goal_for(None)
        rows = await picked(gid, "email", email_ids) if gid else None
        if gid is None or rows is None:
            return LOOK_FIRST
        named = [{"name": r["person_name"]} for r in rows]
        action = {"do": "cancel_emails", "draft_ids": [str(r["id"]) for r in rows]}
        title = f"Stop the email to {_who(named, 'people')}"
        detail = f"To: {_names(named)}. The message stays in Review."
        return await propose(gid, [action], title, detail, f"Stopped. {detail}")

    async def propose_send_draft(person_id: str) -> str:
        """Send a message that is already waiting in Review, as it is written there.
        person_id is from `drafts` in get_workspace. Shows the message and a Send card."""
        gid = goal_for(None)
        rows = await picked(gid, "draft", [person_id]) if gid else None
        if gid is None or rows is None:
            return "No message to them waits in Review for this goal. Offer to write one."
        draft = rows[0]
        subject = draft.get("subject") or ""
        await d.emitter.emit(
            BlockEvent(
                block={
                    "kind": "draft",
                    "subject": subject,
                    "body": draft["body"],
                    "personName": draft["person_name"],
                    "company": draft.get("company") or "",
                }
            )
        )
        return await ask_approval(
            "send_message",
            {
                "goal_id": gid,
                "person_id": person_id,
                "person_name": draft["person_name"],
                "sequence_index": draft["sequence_index"],
                "subject": subject,
                "body": draft["body"],
                # It is in Review already, perhaps edited since: Not now leaves it alone.
                "in_review": True,
            },
            f"Send this message to {draft['person_name']}?",
            "It goes from your Gmail exactly as written. Not now leaves it in Review.",
        )

    async def propose_save_companies(
        companies: list[CompanyToSave], goal_id: str | None = None
    ) -> str:
        """Save companies you found (up to 10) to one of the person's goals, with the open
        role if it is saved for one. Use each company's own domain from the results, never a
        job board's, a news site's or a guessed one."""
        gid = goal_for(goal_id)
        if gid is None:
            return "The person has no active goal to save to."
        if journey_of(gid) == "meet_people":
            return "A meet people goal keeps people, not companies. Offer another goal."
        matches: dict[str, dict[str, Any]] = {}
        for company in companies[:MAX_SAVED_PER_CARD]:
            domain = _host(company.domain)
            if domain is None:
                return f"{company.domain[:80]!r} is not a company's domain."
            saved = (await load(gid, domain)).get("companies", [])
            # Saving again would clear the fit and role it already has.
            if any(c["domain"] == domain for c in saved):
                continue
            # Models remember addresses, and remember them wrong.
            if not _written_in(domain, read) and not await d.tools.sourcing.company(domain):
                return (
                    f"{domain} is in nothing you read this turn, so it may be the wrong site. "
                    "Use web_search for the company's official website, then save that one."
                )
            url = company.role_url.strip()
            matches[domain] = {
                "domain": domain,
                "matched_role_title": company.role.strip()[:300] or None,
                "matched_role_url": url if url.startswith(("https://", "http://")) else None,
            }
        if not matches:
            return "Already saved to this goal."
        lines = [
            f"{m['domain']} ({m['matched_role_title']})" if m["matched_role_title"] else domain
            for domain, m in matches.items()
        ]
        goal = d.pack.goal(gid) or {}
        researched = (
            " Research starts on the best of them." if journey_of(gid) == "job_seeker" else ""
        )
        return await ask_approval(
            "save_companies",
            {"goal_id": gid, "matches": list(matches.values())},
            f'Save {len(lines)} to "{goal.get("title")}"',
            f"{', '.join(lines)}.{researched}",
        )

    return [
        get_workspace,
        propose_company_changes,
        propose_people_changes,
        propose_leave_out_customers,
        propose_do_not_contact,
        propose_cancel_emails,
        propose_send_draft,
        propose_save_companies,
    ]


async def make_changes(api: Any, user_id: uuid.UUID, payload: dict[str, Any]) -> str:
    """The approved changes, in the card's order. A refusal says why, and what was done."""
    for made, action in enumerate(payload["actions"]):
        try:
            await api.act(user_id, payload["goal_id"], action)
        except ConnectorUnavailable as exc:
            if exc.code not in REFUSALS:
                raise
            before = " The changes before it were made." if made else " Nothing was changed."
            return REFUSALS[exc.code] + before
    return str(payload["done"])
