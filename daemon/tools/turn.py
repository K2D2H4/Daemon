"""Which turn a tool call belongs to, for caps that are per turn.

A tool is one object for the life of the process and is told nothing about turns,
so a "five per turn" cap has nowhere to count. `ConversationLoop._answer` calls
`begin()` once per turn; a tool counts with `add` and reads with `count`. The
counter rides the asyncio context, so two turns running at once - a Telegram message
and a delegated voice task - each have their own.

Outside any turn there is nothing to count against and `count` stays 0: a cap built
on this bounds a turn, not a caller that never began one.
"""

from __future__ import annotations

from contextvars import ContextVar

_counts: ContextVar[dict[str, int] | None] = ContextVar("daemon_turn_counts", default=None)


def begin() -> None:
    """Start counting afresh. Called once, at the start of a turn."""
    _counts.set({})


def count(name: str) -> int:
    counts = _counts.get()
    return 0 if counts is None else counts.get(name, 0)


def add(name: str) -> None:
    counts = _counts.get()
    if counts is not None:
        counts[name] = counts.get(name, 0) + 1
