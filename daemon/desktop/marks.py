"""The numbers drawn on what can be pressed. Pure code: no macOS, no pictures.

A number is never used twice in a voice session. The model goes on seeing the old pictures
and sometimes answers with a number from one; if numbers came round again that would be a
press on something else (docs/superpowers/specs/2026-12-29-desktop-control-design.md §3).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from daemon.desktop.driver import Control, Display

MAX_MARKS_PER_DISPLAY = 40
"""Past it the model finds fewer: 28 of 36 at 40, 21 of 36 at 80."""


class StaleMark(LookupError):
    """Issued once, and not on the newest look."""


class UnknownMark(LookupError):
    """Never issued."""


@dataclass(frozen=True, slots=True)
class Mark:
    number: int
    display: int
    control: Control


@dataclass(frozen=True, slots=True)
class Seen:
    """What one look found: every control, and those that got a number."""

    controls: tuple[Control, ...] = ()
    numbered: tuple[Mark, ...] = ()
    unread: frozenset[tuple[int, int]] = frozenset()
    """(pid, window) of each window that may hold more than was listed."""
    displays: tuple[Display, ...] = ()
    pictures: tuple[bytes, ...] = ()
    """Of the displays, in that order, as captured and without the numbers."""


class Marks:
    def __init__(self) -> None:
        self._highest = 0
        self._live: dict[int, Mark] = {}
        self.seen = Seen()  # by the newest look
        self.changes = 0  # how often what is live was replaced

    def issue(
        self,
        controls: Sequence[Control],
        displays: Sequence[Display],
        unread: frozenset[tuple[int, int]] = frozenset(),
        pictures: Sequence[bytes] = (),
    ) -> tuple[Mark, ...]:
        """New numbers for the first `MAX_MARKS_PER_DISPLAY` controls of each display, in
        the order given. Every earlier number is stale from here on."""
        room = {display.index: MAX_MARKS_PER_DISPLAY for display in displays}
        live = {}
        for control in controls:
            display = _holding(control.centre, displays)
            if display is None or not room[display.index]:
                continue
            room[display.index] -= 1
            self._highest += 1
            live[self._highest] = Mark(self._highest, display.index, control)
        self._live = live
        self.seen = Seen(
            tuple(controls), tuple(live.values()), unread, tuple(displays), tuple(pictures)
        )
        self.changes += 1
        return self.seen.numbered

    def resolve(self, number: int) -> Mark:
        if number in self._live:
            return self._live[number]
        raise (StaleMark if 1 <= number <= self._highest else UnknownMark)(number)

    def reset(self) -> None:
        """For a new voice session, which starts again from 1."""
        self._highest, self._live, self.seen = 0, {}, Seen()
        self.changes += 1


def _holding(point: tuple[int, int], displays: Sequence[Display]) -> Display | None:
    x, y = point
    for display in displays:
        if 0 <= x - display.x < display.w and 0 <= y - display.y < display.h:
            return display
    return None
