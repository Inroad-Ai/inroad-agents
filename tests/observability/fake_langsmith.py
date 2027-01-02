"""An in-memory LangSmith: takes runs as the real client does, answers `runs.query` in the
filter language our reader uses, and returns only the fields asked for, newest first."""

from __future__ import annotations

import ast
import copy
import json
import re
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

from langsmith.utils import LangSmithNotFoundError

_FIELDS = (
    "START_TIME", "END_TIME", "ERROR", "METADATA", "PARENT_RUN_IDS", "TRACE_ID", "INPUTS",
    "OUTPUTS", "EXTRA",
)  # fmt: skip
_STRING = re.compile(r'"(?:\\.|[^"\\])*"')


def _json(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


def _time(value: Any) -> datetime | None:
    return datetime.fromisoformat(value) if isinstance(value, str) else value


def _matches(expression: str, metadata: dict[str, Any], is_open: bool) -> bool:
    """As the real one: labels find a run only once it has ended (measured live)."""
    strings = [json.loads(s) for s in _STRING.findall(expression)]
    bare = _STRING.sub("_s", expression)
    bare = re.sub(r"\b(and|or|not)\(", r"\1_(", bare)
    left = iter(strings)

    def value(node: Any) -> Any:
        return next(left) if node.id == "_s" else node.id

    def build(node: Any) -> Any:
        return (
            node.func.id,
            [build(a) if isinstance(a, ast.Call) else value(a) for a in node.args],
        )

    def holds(node: Any) -> bool:
        name, args = node
        if name == "and_":
            if args[0] == ("eq", ["metadata_key", args[0][1][1]]):
                assert args[1][:1] == ("eq",) and args[1][1][0] == "metadata_value"
                found = metadata.get(args[0][1][1])
                return not is_open and found is not None and str(found) == args[1][1][1]
            return all(map(holds, args))
        if name == "eq":
            assert args == ["status", "pending"], args
            return is_open
        if name == "or_":
            return any(map(holds, args))
        assert name == "not_", name
        return not holds(args[0])

    return holds(build(ast.parse(bare, mode="eval").body))


class FakeLangSmith:
    def __init__(self) -> None:
        self.stored: dict[str, dict[str, Any]] = {}
        self.feedback: list[dict[str, Any]] = []
        self.projects: dict[str, str] = {}
        self.queries = 0
        self.fail: Exception | None = None
        self.runs = SimpleNamespace(query=self._query)

    # --- sending ---

    def create_run(self, name: str, inputs: Any, run_type: str, **fields: Any) -> None:
        self._store({"name": name, "inputs": inputs, "run_type": run_type, **fields})

    def update_run(self, run_id: uuid.UUID, **fields: Any) -> None:
        kept = self.stored[str(run_id)]
        extra = {**kept["extra"], **fields.pop("extra", {})}
        kept.update(copy.deepcopy(fields), extra=_json(extra))

    def _store(self, run: dict[str, Any]) -> None:
        run = copy.deepcopy(run)
        project = run.get("project_name") or run["session_name"]
        self.projects.setdefault(project, str(uuid.uuid4()))
        for side in ("inputs", "outputs", "extra"):
            run[side] = _json(run.get(side)) if run.get(side) is not None else None
        self.stored[str(run["id"])] = {**run, "project": self.projects[project]}

    def flush(self, timeout: float | None = None) -> None: ...

    def create_feedback(self, run_id: Any, key: str, **fields: Any) -> None:
        self.feedback.append({"run_id": str(run_id), "key": key, **fields})

    def request_with_retries(self, method: str, path: str, *, json: dict[str, Any]) -> None:
        assert method == "POST"
        if path == "/runs/batch":
            for run in json["post"]:
                self._store(run)
            return
        assert path == "/runs/delete"
        gone = set(json["trace_ids"])
        self.stored = {
            k: r
            for k, r in self.stored.items()
            if not (str(r["trace_id"]) in gone and r["project"] == json["session_id"])
        }

    # --- reading ---

    def read_project(self, *, project_name: str) -> Any:
        if self.fail:
            raise self.fail
        if project_name not in self.projects:
            raise LangSmithNotFoundError(project_name)
        return SimpleNamespace(id=self.projects[project_name])

    def of(self, run: dict[str, Any]) -> dict[str, Any]:
        found: dict[str, Any] = (run["extra"] or {}).get("metadata") or {}
        return found

    def _parents(self, run: dict[str, Any]) -> list[str]:
        ids = [part.split("Z", 1)[1] for part in run["dotted_order"].split(".")]
        return ids[:-1]

    async def _query(
        self,
        *,
        project_ids: list[str],
        filter: str,
        min_start_time: datetime,
        selects: list[str],
        page_size: int,
        timeout: float,
        max_start_time: datetime | None = None,
        is_root: bool | None = None,
        trace_id: str | None = None,
        ids: list[str] | None = None,
    ) -> AsyncIterator[Any]:
        self.queries += 1
        found = []
        for run_id, run in self.stored.items():
            started = _time(run["start_time"])
            assert started is not None
            if (
                run["project"] in project_ids
                and _matches(filter, self.of(run), not run.get("end_time"))
                and started >= min_start_time
                and (max_start_time is None or started < max_start_time)
                and (not is_root or not self._parents(run))
                and (trace_id is None or str(run["trace_id"]) == trace_id)
                and (ids is None or run_id in ids)
            ):
                found.append((started, run_id, run))
        for number, (started, run_id, run) in enumerate(
            sorted(found, key=lambda f: f[0], reverse=True)
        ):
            if self.fail and number == 1:  # breaks off halfway through the answer
                raise self.fail
            whole = {
                "START_TIME": started,
                "END_TIME": _time(run.get("end_time")),
                "ERROR": run.get("error"),
                "METADATA": copy.deepcopy(self.of(run)),
                "PARENT_RUN_IDS": self._parents(run),
                "TRACE_ID": run["trace_id"],
                "INPUTS": copy.deepcopy(run["inputs"]),
                "OUTPUTS": copy.deepcopy(run.get("outputs")),
                "EXTRA": copy.deepcopy(run["extra"]),
            }
            yield SimpleNamespace(
                id=run_id, **{f.lower(): whole[f] if f in selects else None for f in _FIELDS}
            )
        if self.fail and len(found) < 2:
            raise self.fail

    def age(self, run_id: Any, by: timedelta) -> None:
        run = self.stored[str(run_id)]
        run["start_time"] = datetime.now(UTC) - by
