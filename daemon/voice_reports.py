"""The result of a task the owner delegated by voice, for the voice session that queued it.

Measured in real use of v0.1.100: the voice model called `delegate_task` and said it would
make the page; 25 s later the task was done, `LocalSpeaker` refused ("this process holds the
microphone", which the live session does), the result went to Telegram alone, and 12 s after
that the session closed on 30 s of silence. The owner was still in the conversation, heard
nothing, and took it that nothing had been done.

**A mailbox, as `daemon/mic_floor.py` is, and for its reason.** `delegate_task` says which
task was queued, the delegation worker says what became of it, and the live
`VoiceConversation` takes it from here and has its model say it. None of the three imports
another, and a text-only install can import this without the voice layer.

One session at a time: one process has one microphone. A task belongs to the session that
was live when it was queued, and to no later one: when that session is over its tasks are
forgotten here and reported as they were before this module (`delegation.deliver_result`).

Not thread-safe, like `mic_floor`: everything here runs on the one event loop.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass(slots=True)
class Session:
    """One live voice session's side: what it still waits for, and what has come."""

    running: set[int] = field(default_factory=set)
    results: deque[tuple[str, bool]] = field(default_factory=deque)
    """Each a result's text, and whether it has also reached the owner in writing."""

    @property
    def waiting(self) -> bool:
        """Whether a task of this session has not been told to the owner yet: it is still
        running, or its result is here and has not been said."""
        return bool(self.running or self.results)


_live: Session | None = None


def begin() -> Session:
    """A voice session is live. Whatever an earlier one still waited for is dropped."""
    global _live
    _live = Session()
    return _live


def end(session: Session) -> None:
    """It is over. A result that comes for one of its tasks goes the usual way."""
    global _live
    if _live is session:
        _live = None


def queued(task_id: int) -> None:
    """`delegate_task` has queued this task; it runs inside the live session's turn."""
    if _live is not None:
        _live.running.add(task_id)


def waits_for(task_id: int) -> bool:
    """Whether the session that queued this task is still live."""
    return _live is not None and task_id in _live.running


def finished(task_id: int, text: str, *, written: bool) -> bool:
    """The task is over and `text` is its result. True when the session that queued it is
    still live and now has it to say; False when there is none, and nothing was kept."""
    if not waits_for(task_id):
        return False
    assert _live is not None
    _live.running.discard(task_id)
    _live.results.append((text, written))
    return True
