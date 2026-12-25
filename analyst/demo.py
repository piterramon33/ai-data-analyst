"""Settings and limits for running the app as a public demo.

A public deployment answers strangers with the owner's API key, so it is locked
down: sample data only, no code execution, a fixed model, and caps on how much
anyone can ask. Turn it on with ANALYST_DEMO=1. It is off by default.

These caps slow abuse down; they are not the spend limit. The counter lives in
memory and resets when the app restarts. The real ceiling is a spend limit set
on the API key's workspace in the Claude Console.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from datetime import UTC, date, datetime

_TRUE = ("1", "true", "on", "yes")


def _int_env(name: str, default: int) -> int:
    try:
        return max(0, int(os.getenv(name, "")))
    except ValueError:
        return default


@dataclass(frozen=True)
class DemoSettings:
    enabled: bool
    daily_limit: int  # questions per day, all visitors together
    session_limit: int  # questions per browser session
    max_question_chars: int
    max_steps: int  # tool calls the agent may make per question

    @classmethod
    def from_env(cls) -> DemoSettings:
        return cls(
            enabled=os.getenv("ANALYST_DEMO", "").strip().lower() in _TRUE,
            daily_limit=_int_env("ANALYST_DEMO_DAILY_LIMIT", 40),
            session_limit=_int_env("ANALYST_DEMO_SESSION_LIMIT", 5),
            max_question_chars=_int_env("ANALYST_DEMO_MAX_QUESTION_CHARS", 300),
            max_steps=_int_env("ANALYST_DEMO_MAX_STEPS", 8),
        )


class DailyBudget:
    """Counts questions across all visitors and refuses once the day's limit is spent."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._lock = threading.Lock()
        self._day: date | None = None
        self._used = 0

    def _roll(self, today: date) -> None:
        if today != self._day:
            self._day, self._used = today, 0

    def try_spend(self, today: date | None = None) -> bool:
        """Take one question from today's budget. False when none are left."""
        today = today or datetime.now(UTC).date()
        with self._lock:
            self._roll(today)
            if self._used >= self.limit:
                return False
            self._used += 1
            return True

    def remaining(self, today: date | None = None) -> int:
        today = today or datetime.now(UTC).date()
        with self._lock:
            self._roll(today)
            return max(0, self.limit - self._used)
