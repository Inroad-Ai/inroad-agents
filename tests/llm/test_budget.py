from __future__ import annotations

import pytest

from app.llm.budget import BudgetExceeded, LLMBudget


def test_budget_raises_after_max_calls():
    budget = LLMBudget(max_calls=2)
    budget.reserve()
    budget.reserve()
    assert budget.used == 2
    with pytest.raises(BudgetExceeded):
        budget.reserve()
    assert budget.used == 2
