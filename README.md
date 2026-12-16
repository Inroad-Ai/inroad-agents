# inroad-agents

Inroad's agent system: the super agent behind every goal, its sub-agents, and Ask Inroad.
Design: `research/proposals/2026-12-14-agents-architecture.md`.

## Run locally

From the workspace root, `./run-local.sh up` starts everything (Postgres and Redis from
inroad-sourcing's compose file, migrations, and every service including this one on port 8003).
On its own:

```bash
uv sync
cp .env.example .env            # fill in the keys, see below
uv run alembic upgrade head
uv run uvicorn app.main:app --port 8003
uv run arq app.jobs.worker.WorkerSettings
```

## Keys

- `uv run python scripts/generate_service_keypair.py` prints this service's signing key and the
  public entry to add to `SERVICE_AUTH_TRUSTED_ISSUERS` in inroad-api, inroad-sourcing and
  inroad-intelligence.
- `SERVICE_AUTH_TRUSTED_ISSUERS` here holds inroad-api's public key.
- `OPENAI_API_KEY` (or another provider's) is the platform default model. Users can bring their
  own key per agent role through inroad-api.

## Test

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy app tests
```
