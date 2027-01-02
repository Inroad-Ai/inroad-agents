<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/introlee-logo-dark.png">
    <img alt="Introlee" src=".github/assets/introlee-logo-light.png" height="56">
  </picture>
</p>

# introlee-agents

Website: [introlee.com](https://introlee.com)

Introlee's agent system: the super agent behind every goal, its sub-agents, and Ask Introlee.
Design: [agents service architecture](https://github.com/Introlee/introlee-docs/blob/main/docs/architecture/services/agents.md) and [ADR 0013](https://github.com/Introlee/introlee-docs/blob/main/docs/decisions/0013-agents-service-plan-execute-critique.md).

## Run locally

From the workspace root, `./run-local.sh up` starts everything (Postgres and Redis from
introlee-sourcing's compose file, migrations, and every service including this one on port 8003).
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
  introlee-intelligence.
- `SERVICE_AUTH_TRUSTED_ISSUERS` here holds inroad-api's public key.
- `OPENAI_API_KEY` (or another provider's) is the platform default model. Users can bring their
  own key per agent role through introlee-api.
- `LANGSMITH_ENABLED` and `LANGSMITH_API_KEY` turn on the record of agent work that the admin
  console shows (without its text when the person's name is not known). Its caller, inroad-admin, needs its own entry in `SERVICE_AUTH_TRUSTED_ISSUERS`.

## Test

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy app tests
```

## License

Introlee is source-available, not open source. The code is licensed under the [Functional Source License, Version 1.1, Apache 2.0 Future License](LICENSE) (FSL-1.1-Apache-2.0). You may read, run, modify and contribute to it for any purpose except a Competing Use, meaning a commercial product or service that substitutes for Introlee. Two years after each release, that release becomes available under Apache-2.0.

The Introlee name and logo are not covered by the license: see [TRADEMARKS.md](TRADEMARKS.md). Dependency licenses are listed in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). Please read the [Code of Conduct](CODE_OF_CONDUCT.md) and [CONTRIBUTING.md](CONTRIBUTING.md) before contributing.
