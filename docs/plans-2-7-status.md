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
6. **The planner uses function calling, not strict JSON schema.** Free-form briefs are rejected by strict mode, and the validator checks every brief instead.
7. **Turn streams are keyed by thread and turn,** so a replay can only read turns of a thread the user owns.

## After review and live evaluation (15 December)

A fresh review found 3 critical issues (fixed):
- inroad-api's internal tools, the decrypted-key read included, accepted any user. They now need a per-user capability minted for each Ask turn or hand-off, and key reads need `llm:keys`.
- Handed-off runs showed no matches.
- Agent model roles failed the database check.

It also found important issues in plan clean-up, fit scoring, saves, thread concurrency, rejected keys, search speed and goal priority, all fixed. Live scenarios then found eight more bugs, all fixed. See `evals/EVALUATION.md`.

## Deferred (next steps)

- Goal-change events from inroad-api to agents, re-planning on them, and a daily review cron.
- The founder hand-off, described in decision 4.
- A user-facing goal reorder endpoint and drag-to-reorder in the web app. Today only the internal reorder exists, through Ask Inroad's approval.
- Web: the Ask thread list from the server (the API exists, the web still keeps it locally), and following a started plan's progress (`/api/ask/plans/{id}/events` exists).
- Thread summaries for long chats, and pgvector semantic memory.
- Account deletion in inroad-api, which should then call `agents_client.delete_user`.
- Planner stability: keep the better of the planner's plan and the default plan (see evals/EVALUATION.md).
- Founder ranking signals, and saving founder results to inroad-api.
- Trigram indexes for company search (needs the `pg_trgm` extension in the shared database).
- Tests for inroad-api's internal tools were written after the code, not before.
