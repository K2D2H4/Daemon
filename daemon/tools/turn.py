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
_channel: ContextVar[str] = ContextVar("daemon_turn_channel", default="")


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


_message: ContextVar[int | None] = ContextVar("daemon_turn_message", default=None)


def answering(message_id: int | None) -> None:
    """Say which row of the log this turn answers: the id of the message just
    recorded, or None when it could not be resolved. `Companion.record` does, for
    every typed user row."""
    _message.set(message_id)


def answered() -> int | None:
    """The row this turn answers, or None when nobody said - a spoken turn, whose
    utterance is written after its calls, and a caller that began no turn.

    Why this exists (docs/adr/0028, Corrections R10): a tool that acts on the
    owner's word used to take "the newest row of the log" for it. Any row another
    surface wrote while the model was thinking - a voice reply, a proactive line,
    a delegated task's rows - took its place, and a typed "기억해 줘" was refused
    as resting on no words of the owner's.
    """
    return _message.get()


def on_channel(name: str) -> None:
    """Say which channel the calls about to run came in on. `Companion.run_tools`
    does, for every round on every surface."""
    _channel.set(name)


def channel() -> str:
    """The channel of the turn a tool is running in, or "" when nobody said: a tool
    is handed its arguments and nothing about the turn, and one of them
    (`remember`) must not run for a task handed over from a voice session."""
    return _channel.get()
