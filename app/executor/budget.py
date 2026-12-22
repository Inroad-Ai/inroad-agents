"""What one run may spend on live research, shared by every research session of
the run: searches and page reads are paid, so the whole team has one allowance."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

MAX_ROUNDS = 3
MAX_PARALLEL_SESSIONS = 6


@dataclass
class RunBudget:
    searches: int = 20
    reads: int = 40
    sessions: int = 12
    seconds: float = 25 * 60
    started: float = field(default_factory=time.monotonic)
    # Set when the search provider is down or out of credit: no round may count on it.
    web_down: bool = False

    def expired(self) -> bool:
        return time.monotonic() - self.started > self.seconds

    def spend(self, kind: str) -> bool:
        """True when the allowance had one left, and it is now used."""
        if self.expired() or getattr(self, kind) <= 0:
            return False
        setattr(self, kind, getattr(self, kind) - 1)
        return True
