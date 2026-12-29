"""The batch that waits for the owner's yes. What they answered is for the model to judge;
this keeps only what can be checked without a word of it:
docs/superpowers/specs/2026-12-29-desktop-control-design.md §5."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from daemon.desktop.plan import Step

CONFIRM_TTL_SECONDS = 60.0


@dataclass(slots=True)
class Held:
    steps: tuple[Step, ...]
    what: str  # the line the model was told to ask about
    front: tuple[int, int]  # the (pid, window) in front when it was held
    at: float
    spoken_since: bool = False  # the owner has begun a new utterance since


class Confirmations:
    """At most one held batch."""

    def __init__(self, *, now: Callable[[], float] = time.monotonic) -> None:
        self._now = now
        self._held: Held | None = None

    def hold(self, steps: Sequence[Step], what: str, front: tuple[int, int]) -> None:
        """Replaces any earlier hold."""
        self._held = Held(tuple(steps), what, front, self._now())

    def pending(self) -> Held | None:
        """None once `CONFIRM_TTL_SECONDS` have passed."""
        if self._held is not None and self._now() - self._held.at > CONFIRM_TTL_SECONDS:
            self._held = None
        return self._held

    def take(self) -> Held | None:
        """What is pending. Nothing is held afterwards."""
        held, self._held = self.pending(), None
        return held
