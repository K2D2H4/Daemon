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
    role: str  # button | link | checkbox | tab | radio | menuitem | switch
    name: str
    x: int  # points, main display, as are y, w and h
    y: int
    w: int
    h: int


@dataclass(frozen=True, slots=True)
class OwnerInput:
    keys: int  # keyboard events the owner has made, monotonically increasing
    button_down: bool


class DesktopDriver(Protocol):
    """Every method is synchronous and may block."""

    def front(self) -> Front: ...
    def controls(self, front: Front) -> list[Control]: ...
    def press(self, control: Control) -> bool:
        """False: it is no longer that control."""
        ...

    def focus_is_secure(self) -> bool: ...
    def screen(self) -> tuple[int, int]:
        """The main display, in points."""
        ...

    def move(self, x: int, y: int) -> None: ...
    def click(self, x: int, y: int, *, count: int, button: str) -> None:
        """Borrows the pointer and returns it."""
        ...

    def scroll(self, dy: int) -> None: ...
    def chord(self, chord: Chord) -> None: ...
    def type_text(self, text: str) -> None: ...
    def open(self, name: str) -> None:
        """Raises `LookupError` when nothing is called that."""
        ...

    def owner_input(self) -> OwnerInput: ...
