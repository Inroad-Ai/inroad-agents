# CLAUDE.md

Read this before changing anything in this repo.

## What this service is

`inroad-agents` is Inroad's agent system. One super agent writes a plan per goal over a fixed
catalogue of tested sub-agents, runs it, checks every result and re-plans within a budget. Ask
Inroad's chat (the Concierge) is the conversational face of the same agent. Design:
`research/proposals/2026-12-14-agents-architecture.md`.

It is called only by `inroad-api` (the only public API and the owner of user data). It calls
`inroad-api` (fast, user-scoped tools), `inroad-sourcing` and `inroad-intelligence`, each with an
Ed25519 service token (A-03). Port 8003, queue `arq:agents`, issuer `inroad-agents`.

## Layout: modular, one package per module

```
app/core/          settings, database, models (Base, schema agents), errors, logging, security/
app/llm/           per-role model choice (BYOK) and construction
app/prompts/       one prompt file per agent, plus the loader
app/agents/<name>/ one package per agent: agent.py, schemas.py, tools.py
app/catalog/       the fixed sub-agent list and the plan validator
app/journeys/      playbooks (default plans) per journey
app/connectors/<name>/  one package per connector: client.py, tools.py, schemas.py
app/context/  app/memory/  app/runs/  app/executor/  app/critic/
app/conversations/  app/streaming/  app/events/  app/users/  app/jobs/
```

Inside a module the files have fixed jobs: `router.py` HTTP only, `service.py` logic,
`repository.py` the only SQL, `models.py`, `schemas.py`. A module uses another through its
service or repository by name, never by reaching into its tables.

## Rules

- All tables live in schema `agents`. Migrations through Alembic only; the one exception is
  the LangGraph checkpointer's own `setup()`, which runs with `search_path=agents`.
- New migrations use Alembic's random revision ids (`uv run alembic revision --autogenerate
  -m "..."`), as the other repos do. Never sequential numbers like `0001`.
- Every table holding user data has `user_id UUID NOT NULL` from its first migration, and every
  query on it filters by `user_id`. `DELETE /v1/users/{id}` erases a user, chat checkpoints
  included.
- Secrets (service keys, provider keys, a user's LLM key) are `SecretStr`. They are never
  logged, never in a `repr`, an error message or an SSE event. A user's key is held in memory
  for one call only.
- Every fact an agent shows carries a source id. Sends, goal changes and facts about the user
  wait for the user's approval (LangGraph `interrupt()`).
- Long work runs in the worker, never inside a request. SSE routes tail a Redis stream; they
  never run the work inside their own generator.
- Models are configurable per role (`app/llm/`); OpenAI is only the platform default.

## Testing

`uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy app tests`
before every commit. Database tests use `AGENTS_TEST_DB_NAME` (default `inroad_agents_test`),
Redis tests `AGENTS_TEST_REDIS_URL` (default `redis://localhost:6379/14`). Tests never reach the
public network; outbound HTTP goes through `httpx.MockTransport`.

## Git

Work on feature branches, never `staging` or `main` directly. Commit messages are short and
imperative, with no em-dashes, no emojis and no AI or tool attribution.
