# Plans 2 to 7: what was built, decided and deferred (14 December 2026)

Everything is committed locally on feature branches. Nothing is pushed, and no `staging` branch was touched.

| Repo | Branch | What |
|---|---|---|
| inroad-agents | `feat/foundation` → `feat/agents-runtime` | Plan 1 foundation, then the super agent, Concierge, memory, approvals, SSE routes, evals |
| inroad-api | `feat/agents-integration` (from `staging`) | `/internal/v1` tools, `/api/ask` SSE relay, `company_match` hand-off, goal priority, agent model roles |
| inroad-sourcing | `feat/agent-data-search` (from `staging`) | `GET /v1/companies/search`, `/v1/companies/{domain}`, `/v1/jobs/search` over the data we hold |
| inroad-web | `feat/ask-inroad-live` (from `feat/field-notebook-experience`) | Ask Inroad live: streamed answer, tool timeline, approval cards; agent roles in model settings |
| research | `proposals/agents-architecture` | The team-facing proposal |

## How it runs locally

- `./run-local.sh up` starts 9 processes. `INROAD_AGENTS_ENABLED=true` is set in inroad-api's `.env`.
- **Ask Inroad:** the web app sends to `POST /api/ask/threads/{id}/messages`. inroad-api relays agents' SSE stream: answer text, `tool.started` and `tool.completed`, item blocks, and approval cards.
- **Job-seeker match runs:** inroad-api hands the run to agents, and agents works through it:
  1. The planner adjusts the default plan.
  2. Role Scout, Company Scout, Fit Judge and Match Saver run in turn.
  3. Matches are saved through inroad-api.
  4. Agents marks the run finished.
- **Checked live:** Ask through `/api/ask` with real OpenAI over our data, and a match run handed off and completed with a saved match.

## Decisions made (each would cost little to reverse)

1. **Sourcing reads use the existing `research:read` scope and caller list** rather than a new `catalog:read`, keeping the change in sourcing smaller.
2. **Approvals are a pending record in Redis** that `resume` carries out, rather than LangGraph `interrupt()`. Same behaviour for the person: nothing changes until they approve. The decision is also written into the thread's checkpoint, so the next turn knows it.
3. **The plan executor is a small async runner** that works through missions in dependency waves. LangGraph runs the Concierge.
4. **Founder runs are not handed off yet.** Ali's pipeline still runs them. Founder goals work in agents through the founder playbook (Customer Scout over our data) and in Ask Inroad. Handing them off needs an internal "save founder results" tool in inroad-api.
5. **No `general` journey was added to inroad-api** (it needs your approval). Agents already has a `general` playbook for any goal whose journey it doesn't know.
6. **Structured output is picked per provider** (`app/llm/factory.structured`): JSON schema for Gemini, whose function calls send nested objects as JSON text, and function calling for OpenAI-compatible providers, whose strict mode refuses free-form briefs. The validator checks every brief either way.
7. **Turn streams are keyed by thread and turn,** so a replay can only read turns of a thread the user owns.

## After review and live evaluation (15 December)

A fresh review found 3 critical issues (fixed):
- inroad-api's internal tools, the decrypted-key read included, accepted any user. They now need a per-user capability minted for each Ask turn or hand-off, and key reads need `llm:keys`.
- Handed-off runs showed no matches.
- Agent model roles failed the database check.

It also found important issues in plan clean-up, fit scoring, saves, thread concurrency, rejected keys, search speed and goal priority, all fixed. Live scenarios then found eight more bugs, all fixed. See `evals/EVALUATION.md`.

## Gemini, memory, prompts and the daily loop (15 December)

- **Gemini is the platform provider** (`gemini-3.5-flash`, readers on `gemini-3.5-flash-lite`). Every provider's output is read through `app/llm/output.text_of` and its errors through `app/llm/errors` (`llm_rate_limited`, rejected keys), so the web shows a plain message per error code.
- **The Concierge remembers earlier chats:** each thread keeps a short summary (written after the turn, outside the thread lock), and a new chat sees the latest five as data, not instructions. Empty searches widen by dropping filters and say so.
- **Prompts rewritten:** the Concierge (intent, how to search, how to answer, goals and memory) and the planner (what each sub-agent is for, how to choose terms).
- **Agent matches fill Today:** inroad-api researches the best six of each save, two at a time (`research_agent_matches`), as the fixed pipeline does. Every playbook now ends with the saver.
- **Daily review, Boardy-style, off by default** (`INROAD_AGENTS_DAILY_REVIEW_ENABLED` in inroad-api): each user with an active goal is handed to agents once a day. For each goal, most important first, agents starts a new search when the last is a week old and asks for the day's drafts (3 for the top goal, 1 for the next two): a first message for new companies with a contact, a follow-up where a sent message went quiet. Drafts wait in Review; nothing is sent. Each goal leaves an episode that Ask Inroad reads.
- **Goal reorder for users:** `POST /api/goals/order` in inroad-api.

## Projects, threads, goal edits and fit rules (15 December, later)

- **Projects** (`app/projects/`, `/api/projects` in inroad-api, the web's Projects screens in live mode):
  - A request ("Find 10 more companies like Ledgerline") runs as steps: find (a search plan shaped by the request, with what we hold on a named company), research (waits for inroad-api), people, draft, then review.
  - Every step is safe to rerun, and a cron requeues running projects after a restart. Pause and resume are honoured between steps.
  - Approving only marks a project done. Drafts wait in Review; nothing is sent.
  - Founder projects stop at review after saving customers.
- **Ask threads from the server:** list, open (history from the checkpointer) and delete. Threads untouched for 30 days are deleted with their history. A new thread never inherits history left under a reused id.
- **Plan progress** streams into the Ask answer that started it.
- **Goal edits:** an edit that changes what a job-seeker goal searches for starts a new search when agents is on. It counts against the find-matches quota.
- **Goal order:** drag or move goals in Settings (`POST /api/goals/order`).
- **Fit rules:** agents follows inroad-api's location, seniority (years of experience now in the context), and management rules, so agent matches reach Today.

## Deferred (next steps)

- pgvector semantic memory: needs the shared Postgres on the `pgvector/pgvector:pg15` image (the data volume is kept); waiting for approval.
- The founder hand-off (decision 4): it needs an inroad-api tool to save founder results (buyers, emails, proof).
- Account deletion in inroad-api, which should then call `agents_client.delete_user`.
- Planner stability: keep the better of the planner's plan and the default plan.
- Founder ranking signals; inroad-api's skills rule (agents' job items carry no skills).
- Company search speed: a trigram index needs the query rewritten as well as `pg_trgm`.
