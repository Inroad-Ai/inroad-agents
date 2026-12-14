# inroad-agents Foundation Implementation Plan (Plan 1 of 7)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A running `inroad-agents` service (API on port 8003 and arq worker) with service auth both ways, the `agents` schema, a LangGraph checkpointer, user erasure, BYOK model construction, a prompt loader, connector clients, and the SSE event stream that every later agent uses. Plus the team-facing proposal doc.

**Architecture:** A FastAPI app and an arq worker copied in shape from `inroad-intelligence` (feature-first modules, `app/core` shared). All tables live in Postgres schema `agents` in the shared `inroad` database. Ed25519 service tokens (A-03) are verified on every `/v1` route and signed for outbound calls. Live progress is a Redis Stream per turn or plan, served as SSE with `Last-Event-ID` replay.

**Tech Stack:** Python 3.12, FastAPI, SQLAlchemy 2 async + asyncpg, Alembic, arq, Redis Streams, PyJWT (EdDSA), LangGraph + `langgraph-checkpoint-postgres` (psycopg 3), LangChain `init_chat_model` (`langchain-openai`, `langchain-google-genai`, `langchain-groq`), tenacity, httpx, pytest + pytest-asyncio, ruff, mypy, uv.

**Spec:** `/Users/abdullahkazmi/.claude/plans/research-proposals-agent-prop-encapsulated-rabbit-of-b240e74d-3e9d-4c6c-bb67-ae59823b68f3.md` (approved 2026-12-14).

**Later plans (each its own document, written when this one lands):**
- Plan 2: inroad-api integration;
- Plan 3: sourcing company search;
- Plan 4: super agent and the job-seeker, founder and general playbooks;
- Plan 5: Concierge, memory and the Ask SSE routes;
- Plan 6: web;
- Plan 7: evals.

## Global Constraints

- Repo root: `/Users/abdullahkazmi/DevWeekends/InRoad-AI/inroad-agents`, a sibling of the other repos. `git init` with `main`; all work on branch `feat/foundation`. Never touch `staging` in any repo. **Do not create a GitHub remote or push.**
- Port `8003`; arq queue `arq:agents` (refuse `""` and `arq:queue`); service token issuer `inroad-agents`; audience for tokens *to* this service: `inroad-agents`.
- Postgres schema `agents` only. No foreign key to another schema. Migrations only through Alembic, except the LangGraph checkpointer's own `setup()`.
- Every table holding user data has `user_id UUID NOT NULL` from its first migration, and every query on it filters by `user_id`.
- Secrets (keys, tokens, user LLM keys) are `SecretStr`. They are never logged, never in `repr`, never in an error message or an SSE event.
- Layout is modular: one package per module, one prompt file per agent in `app/prompts/`. Follow `inroad-intelligence`'s file jobs: `router.py` (HTTP only), `service.py`, `repository.py` (only SQL), `models.py`, `schemas.py`.
- Tests: real Postgres test DB `inroad_agents_test` (env `AGENTS_TEST_DB_NAME`), each test in a rolled-back transaction; Redis tests on `AGENTS_TEST_REDIS_URL` (default `redis://localhost:6379/14`); no public network (copy intelligence's `_no_outbound_network` fixture); outbound HTTP only through `httpx.MockTransport`.
- Before each commit: `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy app tests`.
- Commit messages: short imperative line, no em-dashes, no emojis, **no AI or tool attribution, no Co-Authored-By trailer**.

## Review Focus

1. **Checkpointer tables in the wrong schema.** If `search_path` isn't applied to the psycopg connection, LangGraph creates `checkpoints*` in `public`, inroad-api's schema. Expect: they exist only in `agents` (Task 5 test).
2. **Erasure that leaves chat history behind.** Checkpoint tables have no `user_id`; deleting a user must remove checkpoints for that user's thread ids, and nobody else's (Task 6 test).
3. **A user's LLM key leaking.** `repr()`, `str()`, a raised error, or a log record of a `ModelChoice` containing the key. Expect: the key never appears (Task 7 test).
4. **Reconnect with an odd `Last-Event-ID`:**
   - malformed or older than the stream (trimmed) → replay from the start;
   - newer than the last event → tail only, no error (Task 10 test).
5. **Redis unavailable mid-turn.** An emit failure must not crash the work it reports on; it is logged once and skipped (Task 10 test).

---

### Task 1: Team proposal doc

**Written for:** the Inroad team (Abdul Moiz, Talha, Ali, Asad), engineers who know the existing repos.

**Files:**
- Create: `/Users/abdullahkazmi/DevWeekends/InRoad-AI/research/proposals/2026-12-14-agents-architecture.md`

- [ ] **Step 1:** In `research`, `git switch -c proposals/agents-architecture`.
- [ ] **Step 2:** Write the doc from the spec, in this order:
  1. why (system of systems);
  2. the two entry points;
  3. a diagram;
  4. super agent, Concierge, catalogue table;
  5. live SSE events table;
  6. context sharing;
  7. memory layers;
  8. BYOK roles;
  9. the changes asked of each repo and who owns them;
  10. build order;
  11. what is out for now (Gmail read, Calendar).

  Mark it as superseding `proposals/agent-proposal.md` §3 to §9. Plain voice, no em-dashes.
- [ ] **Step 3:** `git add proposals/2026-12-14-agents-architecture.md && git commit -m "Add the agents architecture proposal"`.

---

### Task 2: Repo scaffold, settings, health

**Files:**
- Create:
  - `pyproject.toml`, `.gitignore` (`.env`, `.venv/`, caches), `.env.example`, `alembic.ini`, `pytest.ini` (`asyncio_mode = auto`), `Dockerfile` (copy intelligence's);
  - `.github/workflows/ci.yml` (intelligence's, plus a `redis:7` service and `AGENTS_TEST_REDIS_URL`);
  - `CLAUDE.md`, `README.md`;
  - `app/__init__.py`, `app/main.py`;
  - `app/core/{__init__,settings,errors,logging,database,models}.py`, `app/health/{__init__,router}.py`;
  - `tests/__init__.py`, `tests/conftest.py`, `tests/core/test_settings.py`, `tests/health/test_health.py`.

**Interfaces:**
- Produces:
  - `app.core.settings.settings: Settings`;
  - `app.core.models.Base` (metadata schema `"agents"`), `SCHEMA = "agents"`, `in_list(column, values) -> str`;
  - `app.core.database.engine`, `async_session_factory`, `get_db()`, `db_clock(db)`;
  - `app.core.errors.AppError(code, message, status_code=400, details=None)`, `error_body(...)`;
  - `app.core.logging.configure_logging()`, `RequestLoggingMiddleware`, `exception_fields(exc)`;
  - `app.main.create_app()`, `app.main.app`;
  - tests: fixtures `api_client` (httpx `AsyncClient` over ASGI) and `db` (rolled-back `AsyncSession`).

- [ ] **Step 1:** `mkdir -p` the tree; `git init -b main`; empty commit "Start inroad-agents"; `git switch -c feat/foundation`.
- [ ] **Step 2:** `uv init --no-workspace` then dependencies:
  - `uv add fastapi "uvicorn[standard]" httpx pydantic pydantic-settings python-dotenv "sqlalchemy[asyncio]" asyncpg alembic arq "pyjwt[crypto]==2.15.0" tenacity langgraph langgraph-checkpoint-postgres "psycopg[binary,pool]" langchain langchain-openai langchain-google-genai langchain-groq`
  - `uv add --dev pytest pytest-asyncio ruff mypy`

  Copy `[tool.ruff]`, `[tool.ruff.lint]` and `[tool.mypy]` from `inroad-intelligence/pyproject.toml`.
- [ ] **Step 3: Write failing tests.**
  - `tests/core/test_settings.py::test_shared_arq_queue_is_refused`: `Settings(arq_queue_name="arq:queue")` raises `ValueError`.
  - `test_defaults`: `Settings().arq_queue_name == "arq:agents"`, `.service_token_issuer == "inroad-agents"`, `Settings(_env_file=None).agents_callers == []`.
  - `tests/health/test_health.py::test_health_ok`: `GET /health` → `200`, `{"status": "ok"}`.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: FAIL (modules missing).
- [ ] **Step 5: Implement**, copying `inroad-intelligence/app/core/*` with these changes.

  `Settings` fields:
  - `env`, `log_level`, `database_url`, `redis_url`;
  - `arq_queue_name="arq:agents"`;
  - `service_auth_trusted_issuers: str = ""`, `agents_callers: list[str] = []`;
  - `service_token_issuer="inroad-agents"`, `service_token_key_id=""`, `service_token_private_key: SecretStr`, `service_token_lifetime_seconds=120 (60..900)`;
  - `inroad_api_base_url=""`, `sourcing_base_url=""`, `intelligence_base_url=""`, `http_timeout_seconds: float = 15.0 (0<x≤60)`;
  - `platform_llm_provider: Literal["openai","gemini","groq","modelscope"] = "openai"`, `platform_llm_model="gpt-4o-mini"`;
  - `openai_api_key`, `gemini_api_key`, `groq_api_key`, `modelscope_api_key` (all `SecretStr("")`);
  - `modelscope_base_url="https://api-inference.modelscope.ai/v1"`;
  - `llm_timeout_seconds: float = 60.0`.

  Same three validators as intelligence. `SCHEMA = "agents"`. `/health` router as intelligence's. `conftest.py` is copied from intelligence with `AGENTS_TEST_DB_NAME` (default `inroad_agents_test`) and an autouse fixture that blanks every key and `service_auth_trusted_issuers`.
- [ ] **Step 6:** Write `.env.example` (every setting above, placeholders, comments as in intelligence), `CLAUDE.md` (what this service owns, the module layout, the rules in Global Constraints) and `README.md` (run, test, keys).
- [ ] **Step 7:** Run the full check command. Expected: PASS.
- [ ] **Step 8:** `git add -A && git commit -m "Scaffold the agents service with settings and health"`.

---

### Task 3: Service auth both ways

**Files:**
- Create: `app/core/security/{__init__,service_auth,service_auth_keys,service_tokens,dependencies}.py`, `scripts/generate_service_keypair.py`, `tests/support/{__init__,service_tokens}.py`, `tests/core/test_service_tokens.py`.
- Modify: `app/main.py` (lifespan installs the binding, as intelligence's does).

**Interfaces:**
- Produces:
  - `AGENTS_AUDIENCE = "inroad-agents"`;
  - `ServiceScope` (StrEnum): `PLANS_WRITE="plans:write"`, `PLANS_READ="plans:read"`, `CONVERSATIONS_WRITE="conversations:write"`, `EVENTS_WRITE="events:write"`, `USERS_DELETE="users:delete"`;
  - `caller_for(scope) -> Depends` (allow-list `settings.agents_callers`);
  - `ServiceTokenSigner.from_settings()`, async `__call__(*, audience: str, scope: str) -> str`;
  - tests: `tests.support.service_tokens.Issuer`, `bearer(scope, issuer=API)`, `trusted(*issuers) -> str`.

- [ ] **Step 1: Write failing tests** in `tests/core/test_service_tokens.py`:
  - `test_signer_token_verifies_for_target_audience`: a signer built from a generated keypair; the token decoded with the public key has `iss == sub == "inroad-agents"`, `aud == "inroad-sourcing"`, `scope == "research:read"`, and `exp - iat == 120`;
  - `test_signer_unconfigured_raises`: an empty key → `ServiceTokensNotConfigured`, and the message contains no key material.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3: Copy** intelligence's four security modules and test support. Change the audience constant to `AGENTS_AUDIENCE`, the scopes to the enum above, and the allow-list to `settings.agents_callers`. `scripts/generate_service_keypair.py` prints `SERVICE_TOKEN_KEY_ID` / `SERVICE_TOKEN_PRIVATE_KEY` and the public entry for sourcing's, intelligence's and inroad-api's `SERVICE_AUTH_TRUSTED_ISSUERS`.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** `git commit -m "Verify inroad-api tokens and sign our own"`.

---

### Task 4: The agents schema

**Files:**
- Create:
  - `alembic/env.py` (intelligence's, `SCHEMA="agents"`, same `include_name` filter), `alembic/script.py.mako`, `alembic/versions/0001_agents_schema.py`;
  - `app/models.py` (imports every model);
  - model modules: `app/runs/models.py` (`Plan`, `Mission`, `Artifact`), `app/memory/models.py` (`MemoryFact`, `Episode`), `app/events/models.py` (`GoalEvent`), `app/conversations/models.py` (`Conversation`), each package with `__init__.py`;
  - `tests/test_migrations.py`.

**Interfaces:**
- Produces these tables (all `id UUID PK default gen_random_uuid()`, `user_id UUID NOT NULL`, `created_at timestamptz default now()`, plus):

  | Table | Columns |
  |---|---|
  | `plans` | `goal_id UUID NULL`, `api_run_id UUID NULL`, `trigger text`, `status text CHECK in (pending,running,completed,failed,cancelled)`, `budget jsonb`, `plan jsonb`, `planner_model text NULL`, `goal_intent_version int NULL`, `lease_expires_at timestamptz NULL`, `finished_at timestamptz NULL`, `error_code text NULL` |
  | `missions` | `plan_id UUID → plans.id ON DELETE CASCADE`, `agent text`, `brief jsonb`, `after text[]`, `status text CHECK in (pending,running,completed,failed,cancelled,skipped)`, `attempt int default 0`, `cost jsonb`, `output_artifact_ids uuid[]`, `error_code text NULL`, `started_at`, `finished_at` |
  | `artifacts` | `plan_id UUID NULL → plans.id ON DELETE SET NULL`, `kind text`, `key text NULL` (e.g. domain, for reuse), `payload jsonb`, `sources jsonb`, `produced_by text` |
  | `memory_facts` | `section text CHECK in (identity,story,work,offers,constraints,preferences,private,history)`, `key text`, `value jsonb`, `source_kind text`, `source_ref text NULL`, `status text CHECK in (proposed,confirmed,rejected,superseded)`, `goal_id UUID NULL`, `valid_from timestamptz default now()`, `valid_to timestamptz NULL`, `confirmed_at timestamptz NULL`, `search tsvector GENERATED` from `key \|\| value::text` with a GIN index |
  | `episodes` | `goal_id UUID NULL`, `plan_id UUID NULL`, `summary text`, `outcome jsonb` |
  | `goal_events` | `goal_id UUID`, `kind text`, `intent_version int NULL`, `priority int NULL`, `payload jsonb`, UNIQUE (`goal_id`, `kind`, `intent_version`, `priority`) for idempotency |
  | `conversations` | `thread_id text UNIQUE`, `title text`, `summary text NULL`, `updated_at timestamptz` |

  Indexes: `(user_id, created_at)` on every table; `plans(status, lease_expires_at)`.

- [ ] **Step 1: Write failing tests** in `tests/test_migrations.py`:
  - `test_upgrade_creates_tables_in_agents_schema`: after `alembic upgrade head` on the test DB, `information_schema.tables` for `table_schema='agents'` ⊇ the 7 names;
  - `test_every_table_has_non_null_user_id`: for each of the 7, `is_nullable='NO'` for `user_id`;
  - `test_migrations_touch_no_other_schema`: no table in `public` is created by this migration (count before == after).
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Write the models (SQLAlchemy 2 typed `Mapped[...]`, `Base` from core) and the migration by hand. It creates schema `agents` if missing, like intelligence's `env.py`.
- [ ] **Step 4:** Run. Expected: PASS. Also run `uv run alembic upgrade head` against the dev DB, then `uv run alembic check`. Expected: "No new upgrade operations detected".
- [ ] **Step 5:** `git commit -m "Add the agents schema"`.

---

### Task 5: LangGraph checkpointer in the agents schema

**Files:**
- Create: `app/core/checkpointer.py`, `tests/core/test_checkpointer.py`.
- Modify: `app/main.py` (lifespan opens the saver, runs `setup()` once and keeps it on `app.state.checkpointer`).

**Interfaces:**
- Produces:
  - `checkpointer_dsn(database_url: str) -> str`: strips `+asyncpg` and appends `options=-csearch_path%3Dagents`, keeping any existing query;
  - `async open_checkpointer() -> AsyncContextManager[AsyncPostgresSaver]`;
  - `async delete_threads(saver, thread_ids: list[str]) -> None`.

- [ ] **Step 1: Write failing tests:**
  - `test_dsn_sets_agents_search_path`: `checkpointer_dsn("postgresql+asyncpg://u:p@h:5432/inroad")` == `"postgresql://u:p@h:5432/inroad?options=-csearch_path%3Dagents"`;
  - `test_setup_creates_tables_only_in_agents`: after `setup()` on the test DB, `checkpoints` exists in `agents` and **not** in `public`;
  - `test_delete_threads_removes_only_given_threads`: put checkpoints for threads `a` and `b`, delete `["a"]`, and `b` remains.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. Use `AsyncPostgresSaver.from_conn_string(checkpointer_dsn(...))`. Delete threads with the saver's `adelete_thread(thread_id)` for each id.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** `git commit -m "Keep LangGraph checkpoints in the agents schema"`.

---

### Task 6: User erasure route

**Files:**
- Create: `app/users/{__init__,router,service}.py`, `tests/users/test_erase.py`.
- Modify: each module's `repository.py` gets `delete_for_user(db, user_id) -> int` (runs, memory, events, conversations), and `app/main.py` includes the router.

**Interfaces:**
- Produces: `DELETE /v1/users/{user_id}`, scope `users:delete`, returns `204`. `users.service.erase(db, saver, user_id)` deletes in one transaction, then removes checkpoints for the user's `conversations.thread_id`s.

- [ ] **Step 1: Write failing tests:**
  - `test_without_keys_is_503`;
  - `test_wrong_scope_is_insufficient_scope`;
  - `test_untrusted_issuer_is_401` (copy intelligence's `test_route_auth.py` pattern);
  - `test_erases_only_that_user`: seed one row in every table for users U1 and U2, plus checkpoints for both users' threads; `DELETE /v1/users/{U1}` → 204; U1 has 0 rows in every table and its threads have no checkpoints; U2 is untouched;
  - `test_erasing_unknown_user_is_204`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement: a thin router, the service orchestrating, SQL only in the repositories.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** `git commit -m "Erase a user's plans, memory and chat history on request"`.

---

### Task 7: BYOK model registry and factory

**Files:**
- Create: `app/llm/{__init__,roles,registry,factory,budget}.py`, `tests/llm/test_registry.py`, `tests/llm/test_factory.py`, `tests/llm/test_budget.py`.

**Interfaces:**
- Produces:
  - `AgentRole(StrEnum)`: `CONCIERGE="agent_concierge"`, `PLANNER="agent_planner"`, `WRITER="agent_writer"`, `READER="agent_reader"`;
  - `ModelChoice` (frozen dataclass): `provider: Literal["openai","gemini","groq","modelscope"]`, `model: str`, `api_key: SecretStr`, `source: Literal["platform","user"]`; `__repr__` omits the key;
  - `class KeyResolver(Protocol)`: `async def user_choice(self, user_id: UUID, role: AgentRole) -> ModelChoice | None`. Plan 2 implements it over inroad-api; here `NoUserKeys` returns `None`;
  - `async resolve(user_id, role, resolver) -> ModelChoice`: the user choice if any, else the platform choice from settings; raises `LLMNotConfigured` if the platform key is empty;
  - `build_chat_model(choice: ModelChoice) -> BaseChatModel`: `init_chat_model(model, model_provider=..., api_key=..., timeout=settings.llm_timeout_seconds, max_retries=2)`. Providers: `openai`→`"openai"`, `gemini`→`"google_genai"`, `groq`→`"groq"`, `modelscope`→`"openai"` with `base_url=settings.modelscope_base_url`;
  - `LLMBudget(max_calls: int)`: `.reserve() -> None` raises `BudgetExceeded` when spent; `.used: int`.

- [ ] **Step 1: Write failing tests:**
  - `test_platform_default_is_openai_from_settings`;
  - `test_user_choice_wins`;
  - `test_missing_platform_key_raises_llm_not_configured`;
  - `test_key_never_in_repr_or_str_or_error` (with key `"sk-SECRET123"`: `repr(choice)`, `str(choice)`, and the `LLMNotConfigured` message don't contain `SECRET123`);
  - `test_modelscope_uses_openai_provider_with_base_url` (the built model is a `ChatOpenAI` whose `openai_api_base` equals `settings.modelscope_base_url`; building makes no network call);
  - `test_gemini_maps_to_google_genai`;
  - `test_budget_raises_after_max_calls`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** `git commit -m "Build chat models per role from the user's key or the platform key"`.

---

### Task 8: Prompt loader

**Files:**
- Create: `app/prompts/{__init__,loader}.py`, `app/prompts/_grounding_rules.md`, `tests/prompts/test_loader.py`, `tests/prompts/fixtures/{hello.md,with_include.md}`.

**Interfaces:**
- Produces: `Prompt` (frozen): `name`, `text`, `version` (first 12 hex characters of the sha256 of the raw file bytes after includes); `load_prompt(name: str, *, directory: Path = PROMPTS_DIR, **values: str) -> Prompt`.
  - Placeholders use `string.Template` `${name}` syntax.
  - A line exactly `@include <file>` is replaced by that file's text (no nesting).
  - A missing value raises `KeyError`; an unknown prompt raises `FileNotFoundError`.
  - Each later agent adds its own `app/prompts/<agent>.md`.
- `_grounding_rules.md` holds the shared rule text, from spec principle 5: every fact needs a source id from the given data; never state a company, role or person fact from memory; never guess an email; say what is missing instead.

- [ ] **Step 1: Write failing tests:**
  - `test_substitutes_values`;
  - `test_missing_value_raises_key_error`;
  - `test_include_inlines_partial`;
  - `test_version_changes_when_file_changes` (write to `tmp_path`, load, edit, load again);
  - `test_unknown_prompt_raises`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** `git commit -m "Load versioned prompt files, one per agent"`.

---

### Task 9: Connector clients and tool registry

**Files:**
- Create: `app/connectors/{__init__,base,registry}.py`, `app/connectors/{inroad_api,sourcing,intelligence}/{__init__,client}.py`, `tests/connectors/test_base.py`, `tests/connectors/test_registry.py`.

**Interfaces:**
- Produces:
  - `ToolSpec` (frozen): `name: str`, `label: str` (shown in SSE, e.g. "Searching our company data"), `access: Literal["read","write","approval"]`, `cost_unit: Literal["none","model","sourcing","enrichment"]`, `needs_connection: str | None = None`;
  - `class ServiceClient`:
    - `__init__(base_url: str, audience: str, signer: TokenProvider, *, transport: httpx.AsyncBaseTransport | None = None, timeout: float)`;
    - `async request(method, path, *, scope: str, json=None, params=None) -> httpx.Response`. It signs `Authorization: Bearer`, sets `follow_redirects=False`, retries with tenacity (3 attempts, exponential, 429/502/503/504 only), and raises `ConnectorUnavailable` (no body text) after the last attempt or on an empty `base_url`;
  - `InroadApiClient(ServiceClient)` with audience `"inroad-api"`; `SourcingClient` with `"inroad-sourcing"`; `IntelligenceClient` with `"inroad-intelligence"`, each built from settings by `from_settings()`;
  - `ToolRegistry`: `.register(spec: ToolSpec, fn: Callable[..., Awaitable[Any]])` raises `ValueError` on a duplicate name; `.get(name) -> (ToolSpec, fn)` raises `KeyError`; `.specs(allowed: Iterable[str]) -> list[ToolSpec]`.

- [ ] **Step 1: Write failing tests:**
  - `test_request_signs_for_audience` (MockTransport captures the header; decoding it gives the audience and scope);
  - `test_retries_503_then_succeeds` (2 attempts);
  - `test_does_not_follow_redirect` (302 is returned, not followed);
  - `test_gives_up_with_connector_unavailable_and_no_body`;
  - `test_empty_base_url_is_unavailable`;
  - `test_duplicate_tool_rejected`;
  - `test_specs_filters_by_allow_list`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** `git commit -m "Add signed clients for api, sourcing and intelligence and a tool registry"`.

---

### Task 10: Live events and SSE

**Files:**
- Create: `app/streaming/{__init__,events,log,emitter,sse}.py`, `tests/streaming/test_log.py`, `tests/streaming/test_emitter.py`, `tests/streaming/test_sse.py`.

**Interfaces:**
- Produces:
  - **`events.py`:** a pydantic discriminated union on `type`, covering every event in the spec table:
    - `turn.started`, `message.delta`, `tool.started`, `tool.completed`, `tool.failed`, `workflow.started`;
    - `mission.started`, `mission.completed`, `mission.failed`;
    - `block`, `approval.required`, `memory.proposed`, `turn.completed`, `error`.

    Each has `seq: int | None` (filled by the log) and `at: datetime`. `TERMINAL = {"turn.completed", "error", "plan.finished"}`; add `plan.finished` for plan streams.
  - **`log.py` `EventLog(redis)`:**
    - `async append(stream_key: str, event) -> int` (`XADD` to `agents:events:{key}`, `seq` from a per-stream `INCR` counter, `EXPIRE` 7200 s);
    - `async read_after(stream_key, after_seq: int) -> list[Event]`;
    - `async tail(stream_key, after_seq, block_ms: int) -> list[Event]`.
  - **`emitter.py` `Emitter(log, stream_key)`:**
    - `async emit(event) -> None`: never raises; on a Redis error it logs `streaming.emit_failed` once per emitter and drops the event;
    - `tool(name: str, label: str, args_summary: str)`: an async context manager yielding a handle with `.done(summary: str, sources: int = 0)`. It emits `tool.started`, then `tool.completed` with `duration_ms`, or `tool.failed` with `reason="tool_error"` if the block raises (and re-raises);
    - `mission(agent: str, label: str)`: the same, with `mission.*` events.
  - **`sse.py`:** `sse_stream(log, stream_key, last_event_id: str | None, *, keepalive_s: float = 15.0) -> AsyncIterator[str]`:
    - yields `id: {seq}\ndata: {json}\n\n` per event, and `: keep-alive\n\n` when idle;
    - stops after a terminal event;
    - `last_event_id` that is malformed, or below the oldest kept seq → replay from the start; above the newest → tail only;
    - `sse_response(...) -> StreamingResponse` with media type `text/event-stream` and the headers inroad-api's `routers/companies.py` `_sse` uses.

- [ ] **Step 1: Write failing tests** (real Redis on `AGENTS_TEST_REDIS_URL`, flushed per test):
  - `test_append_assigns_rising_seq`;
  - `test_read_after_returns_only_newer`;
  - `test_tool_context_emits_started_then_completed_with_summary`;
  - `test_tool_context_emits_failed_and_reraises`;
  - `test_emit_survives_redis_down` (log built on a client to a closed port; `emit` returns, and one warning is logged);
  - `test_sse_replays_then_stops_on_terminal`;
  - `test_sse_resumes_after_last_event_id`;
  - `test_sse_malformed_last_event_id_replays_all`;
  - `test_sse_future_last_event_id_tails_only`;
  - `test_sse_sends_keepalive_when_idle` (`keepalive_s=0.05`).
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** `git commit -m "Stream live events over SSE with replay from the last event id"`.

---

### Task 11: Worker, recovery cron, local stack and keys

**Files:**
- Create: `app/jobs/{__init__,worker,recover_plans}.py`, `app/runs/repository.py` (add `expire_running_plans(db, now) -> int`), `tests/jobs/test_recover_plans.py`.
- Modify (outside this repo, local only, no git): `/Users/abdullahkazmi/DevWeekends/InRoad-AI/run-local.sh`, and the `.env` files of inroad-agents, inroad-sourcing, inroad-intelligence and inroad-api.

**Interfaces:**
- Produces:
  - `recover_plans(ctx)` cron every 5 minutes, fixed job id `agents-recover-plans`: marks `plans` with `status='running' AND lease_expires_at < db_clock()` as `failed` with `error_code='abandoned'` and `finished_at`, and their running missions as `failed`;
  - `WorkerSettings` (`functions=[]`, `cron_jobs=[recover_plans cron]`, `queue_name=settings.arq_queue_name`, on-startup `configure_logging()`).

- [ ] **Step 1: Write failing tests:**
  - `test_expired_running_plan_is_abandoned`;
  - `test_unexpired_and_finished_plans_untouched`;
  - `test_missions_of_abandoned_plan_fail`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS. Commit: `git commit -m "Abandon plans whose lease expired"`.
- [ ] **Step 5: Local keys (no secrets printed).**
  - Run `uv run python scripts/generate_service_keypair.py` and write its private lines into `inroad-agents/.env`.
  - Fill `.env`, the same way the other repos' `.env` files were set up: shared `DATABASE_URL`, `REDIS_URL`, `AGENTS_CALLERS=["inroad-api"]`, `SERVICE_AUTH_TRUSTED_ISSUERS` (inroad-api's public entry, derived from its private key as before), `INROAD_API_BASE_URL=http://127.0.0.1:8000`, `SOURCING_BASE_URL=http://127.0.0.1:8001`, `INTELLIGENCE_BASE_URL=http://127.0.0.1:8002`, `OPENAI_API_KEY` from inroad-api's `.env`.
  - Append agents' public entry to sourcing's and intelligence's `SERVICE_AUTH_TRUSTED_ISSUERS`. Add `inroad-agents` to sourcing's `RESEARCH_COLLECT_CALLERS`, `RESEARCH_READ_CALLERS`, `PEOPLE_READ_CALLERS` and `SIGNAL_READ_CALLERS`, and to intelligence's `INTELLIGENCE_CALLERS`.
  - Add `INROAD_AGENTS_BASE_URL=http://127.0.0.1:8003` to inroad-api's `.env` (read from Plan 2 on).
- [ ] **Step 6: `run-local.sh`.**
  - Add `AGENTS="$ROOT/inroad-agents"` and services `agents-api` (`.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8003`) and `agents-worker` (`.venv/bin/arq app.jobs.worker.WorkerSettings`) to `SERVICES` and `start_service`.
  - Add `"$AGENTS"` to the migration loop.
  - Update the header comment (9 processes; agents → schema `agents`).
- [ ] **Step 7: Verify end to end.**
  - `./run-local.sh down && ./run-local.sh up` → 9 `up` lines.
  - `curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8003/health` → `200`.
  - The scratchpad script `auth_check.py` pattern from setup: a token signed with inroad-api's key for audience `inroad-agents`, scope `users:delete`, on `DELETE /v1/users/<random uuid>` → `204`.
  - A token signed by agents for `inroad-sourcing` (`research:read`) on a random research id → `404` (accepted); for `inroad-intelligence` (`matches:read`) → `200`.
  - `docker exec inroad-sourcing-postgres psql -U inroad -d inroad -tAc "select count(*) from information_schema.tables where table_schema='agents'"` → at least 7 plus the checkpoint tables.
- [ ] **Step 8:** Update `/Users/abdullahkazmi/.claude/projects/-Users-abdullahkazmi-DevWeekends-InRoad-AI/memory/inroad-shared-db.md` to say 9 processes, including agents on 8003.
