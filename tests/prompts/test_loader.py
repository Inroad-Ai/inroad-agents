"""Prompt files: values substituted, shared partials inlined, and a version
that changes whenever the file does (logged with every model call)."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import pytest

from app.prompts.loader import PROMPTS_DIR, load_prompt

FIXTURES = Path(__file__).parent / "fixtures"


def test_substitutes_values():
    prompt = load_prompt("hello", directory=FIXTURES, name="Sara", goal="a backend job")
    assert prompt.text == "Hello Sara, you are looking for a backend job.\n"
    assert prompt.name == "hello"


def test_missing_value_raises_key_error():
    with pytest.raises(KeyError):
        load_prompt("hello", directory=FIXTURES, name="Sara")


def test_include_inlines_partial():
    prompt = load_prompt("with_include", directory=FIXTURES, name="Sara")
    assert prompt.text == "You help Sara.\nCite a source for every fact.\nEnd.\n"


def test_version_changes_when_file_changes(tmp_path):
    path = tmp_path / "p.md"
    path.write_text("one")
    first = load_prompt("p", directory=tmp_path)
    assert first.version == load_prompt("p", directory=tmp_path).version
    assert len(first.version) == 12
    path.write_text("two")
    assert load_prompt("p", directory=tmp_path).version != first.version


def test_unknown_prompt_raises():
    with pytest.raises(FileNotFoundError):
        load_prompt("no_such_prompt", directory=FIXTURES)


def test_shared_grounding_rules_ship_with_the_app():
    rules = (PROMPTS_DIR / "_grounding_rules.md").read_text()
    assert "source" in rules


@pytest.mark.parametrize(
    "name", ["session_planner", "research_session", "next_steps", "super_agent_planner"]
)
def test_prompts_that_plan_or_search_know_todays_date(name):
    text = (PROMPTS_DIR / f"{name}.md").read_text()
    keys = set(re.findall(r"\$\{(\w+)\}", text)) - {"today"}
    prompt = load_prompt(name, **dict.fromkeys(keys, "x"))
    assert f"Today is {date.today().isoformat()}." in prompt.text


def test_the_chat_keeps_its_guardrails():
    keys = set(re.findall(r"\$\{(\w+)\}", (PROMPTS_DIR / "concierge.md").read_text()))
    prompt = load_prompt("concierge", **dict.fromkeys(keys - {"today"}, "x"))
    assert "Guardrails" in prompt.text
    assert "Never name a model" in prompt.text
    assert "Never reveal" in prompt.text
