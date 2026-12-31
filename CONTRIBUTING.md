# Contributing to introlee-agents

Thanks for helping out. Please read this once before opening a pull request.
The shared rules for every IntroLee repo (branch flow, hooks, commit messages)
live in [introlee-api's guide](https://github.com/IntroLee-Ai/introlee-api/blob/staging/CONTRIBUTING.md).
This file covers what is specific to this repo.

## Branches

- Branch from `staging` and open your pull request into `staging`. `main` only receives release pull requests from `staging`, and CI rejects any other pull request into `main`.
- Nobody pushes directly to `staging` or `main`. Use a pull request, and wait for one approval and a green CI run.
- Use a short branch name with a prefix: `feat/`, `fix/`, `refactor/`, `chore/`, `docs/`.

## Getting set up

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/IntroLee-Ai/introlee-agents.git
cd introlee-agents
uv sync
cp .env.example .env     # fill in the values the README lists
```

See the README for how to start the service and its dependencies.
Agents holds the prompts and agent logic. Keep prompts in the existing prompt files, and add or update an eval under `evals/` when you change agent behavior.

## Before you push

CI runs these four checks. Run them yourself first:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy app tests
uv run pytest
```

Add or update tests for the behavior you change. If you change a database
table, add a new Alembic migration. Never edit the database by hand.

## Sign your commits (DCO)

Every commit must carry a `Signed-off-by` line, which says you wrote the change
or have the right to submit it under this repo's license
([developercertificate.org](https://developercertificate.org)):

```bash
git commit -s -m "Add retry for failed jobs"
```

## Security

- Never commit `.env` files, keys, tokens or passwords. CI scans for secrets.
- Report vulnerabilities privately. See [SECURITY.md](SECURITY.md).

## Conduct

Be kind. This project follows the [Code of Conduct](CODE_OF_CONDUCT.md).
