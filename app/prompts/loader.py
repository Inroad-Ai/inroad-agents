"""One prompt file per agent in this folder. `${name}` placeholders are
filled at load time, `${today}` for every prompt; a line `@include <file>`
inlines a shared partial (one level, no nesting). The version is a hash of the
assembled template, logged with every model call so a change in behaviour can
be traced to a prompt edit."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from string import Template

from app.observability.context import remember_prompt

PROMPTS_DIR = Path(__file__).resolve().parent
_INCLUDE = "@include "


@dataclass(frozen=True)
class Prompt:
    name: str
    text: str
    version: str


def _assemble(path: Path) -> str:
    lines = []
    for line in path.read_text().splitlines(keepends=True):
        if line.startswith(_INCLUDE):
            lines.append((path.parent / line[len(_INCLUDE) :].strip()).read_text())
        else:
            lines.append(line)
    return "".join(lines)


def load_prompt(name: str, /, *, directory: Path = PROMPTS_DIR, **values: str) -> Prompt:
    template = _assemble(directory / f"{name}.md")
    version = hashlib.sha256(template.encode()).hexdigest()[:12]
    filled = {"today": date.today().isoformat()} | values
    prompt = Prompt(name=name, text=Template(template).substitute(filled), version=version)
    # Lets a model call be matched to its prompt and version (app/observability).
    remember_prompt(prompt)
    return prompt
