"""What `BatchRunner` needs from the machine. The one real implementation is macOS;
the runner sees only this, so it is tested with a fake."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from daemon.desktop.plan import Chord


@dataclass(frozen=True, slots=True)
class Front:
    pid: int
    app: str
    window: int  # window id of the focused window; 0 = none


@dataclass(frozen=True, slots=True)
class Control:
    ref: int  # opaque to the runner; valid for this driver's last `controls()` only
    # button | link | checkbox | tab | radio | menuitem | menu | popup | combobox | switch |
    # disclosure | field | cell | row | text | image
    role: str
    name: str
    x: int  # points from the main display's top left, as are y, w and h
    y: int
    w: int
    h: int
    pressable: bool = True  # False: `press` cannot reach it, so it takes a click at its centre


@dataclass(frozen=True, slots=True)
class OwnerInput:
    keys: int  # keyboard events the owner has made, monotonically increasing
    button_down: bool


class UnknownApp(LookupError):
    """Nothing is called what `open` was asked for."""


class DesktopDriver(Protocol):
    """Every method is synchronous and may block."""

    def front(self) -> Front: ...
    def controls(self, front: Front) -> list[Control]:
        """Their `ref`s are valid only until the next `controls()`.

        What is in a field is never read, only what the field is called. A name may come
        from a label's text, one line of at most 80 characters, when that text cannot be
        edited; never from the value of anything that can.

        A driver that gives up part-way through a large window may also have a
        `controls_truncated: bool` attribute, true when the last list is not all of them;
        one without it is taken to list everything."""
        ...

    def press(self, control: Control) -> bool:
        """False: it is no longer that control. Pressing a field gives it the keyboard."""
        ...

    def focus_is_secure(self) -> bool: ...
    def screen(self) -> tuple[int, int]:
        """The main display, in points."""
        ...

    def on_a_display(self, x: int, y: int) -> bool:
        """Whether any active display shows this point. A display left of or above the
        main one has negative coordinates."""
        ...

    def move(self, x: int, y: int) -> None: ...
    def click(self, x: int, y: int, *, count: int, button: str) -> None:
        """Borrows the pointer and returns it. Every mouse-down it sends must be paired
        with its mouse-up, however slow the call is: the runner cannot cancel it, and a
        button left down is a drag the owner did not start."""
        ...

    def scroll(self, dy: int) -> None: ...
    def chord(self, chord: Chord) -> None: ...
    def type_text(self, text: str) -> None: ...
    def open(self, name: str) -> None:
        """Raises `UnknownApp` when nothing is called that."""
        ...

    def owner_input(self) -> OwnerInput:
        """The owner's input only. The driver's own synthetic events are excluded, from
        the key count and from `button_down`: the runner compares against one baseline per
        batch and would read its own typing as the owner taking over."""
        ...
