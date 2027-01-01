from __future__ import annotations

from app.observability.callback import blocked_call


class BudgetExceeded(RuntimeError):
    pass


class LLMBudget:
    """Model calls allowed in one run or turn, reserved before each call is sent."""

    def __init__(self, max_calls: int) -> None:
        self.max_calls = max_calls
        self.used = 0

    def reserve(self) -> None:
        if self.used >= self.max_calls:
            blocked_call("budget_exceeded")
            raise BudgetExceeded("model call budget spent")
        self.used += 1
