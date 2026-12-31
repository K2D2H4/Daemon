"""What `BatchRunner` needs from the machine. The one real implementation is macOS;
the runner sees only this, so it is tested with a fake."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from daemon.desktop.plan import Chord


@dataclass(frozen=True, slots=True)
class Front:
    pid: int
    app: str
    window: int  # window id of the focused window; 0 = none


@dataclass(frozen=True, slots=True)
class Display:
    index: int  # 1 is the main one, then left to right
    x: int  # points from the main display's top left, as is y
    y: int
    w: int
    h: int
    builtin: bool = False  # the laptop's own panel; the main one is whichever has the menu bar


@dataclass(frozen=True, slots=True)
class Control:
    # Opaque to the runner. Good until the listing it came from is made again: one from
    # `controls()` until the next `controls()`, one from `visible_controls()` until the
    # next `visible_controls()`. Never given to another control.
    ref: int
    # button | link | checkbox | tab | radio | menuitem | menu | popup | combobox | switch |
    # disclosure | field | cell | row | text | image
    role: str
    name: str
    x: int  # points from the main display's top left, as are y, w and h
    y: int
    w: int
    h: int
    pressable: bool = True  # False: `press` cannot reach it, so it takes `click_control`
    pid: int = 0  # whose it is, and in which window; 0 = the front window's
    window: int = 0
    # What can be seen of its window, as rectangles (x, y, w, h, in points) that do not
    # overlap: a number drawn outside them may be on something else. Empty = not known.
    shown: tuple[tuple[float, float, float, float], ...] = field(default=(), compare=False)

    @property
    def centre(self) -> tuple[int, int]:
        return self.x + self.w // 2, self.y + self.h // 2


@dataclass(frozen=True, slots=True)
class OwnerInput:
    keys: int  # keyboard events the owner has made, monotonically increasing
    button_down: bool


class UnknownApp(LookupError):
    """Nothing is called what `open` was asked for."""


class DesktopDriver(Protocol):
    """Every method is synchronous and may block. `Looker` calls `displays`, `capture` and
    `visible_controls` from a thread of its own, beside `BatchRunner`'s."""

    def front(self) -> Front: ...
    def controls(self, front: Front) -> list[Control]:
        """Those of the front window and its menu bar.

        What is in a field is never read, only what the field is called. A name may come
        from a label's text, one line of at most 80 characters, when that text cannot be
        edited; never from the value of anything that can.

        A driver that gives up part-way through a large window may also have a
        `controls_truncated: bool` attribute, true when the last list is not all of them;
        one without it is taken to list everything. `controls_unread: bool` beside it
        says that part of the reason is something that could not be read."""
        ...

    def visible_controls(self, *, limit_seconds: float) -> list[Control]:
        """Those that can be seen in every on-screen window of every application, whatever
        window is in front: the front window's first, then window by window from the
        front. Within a window: what is in an open menu, popover or sheet, then what is in a
        web page, then the rest; and in each of these what can be pressed, then tabs, then
        text, cells and images. The first ones get the numbers (`Marks.issue`). One covered
        by a window above its own, or scrolled out of view, is left out. What it has when the
        time is up.

        A driver may also have a `controls_coming: bool` attribute, true when an
        application was only just asked to describe its content and the last list is
        without it: the same screen will list more in a few seconds. And
        `windows_unread: frozenset[tuple[int, int]]`, the (pid, window) of each window of
        which the last list may not hold everything, for that reason, for want of time or
        for its size; one without it is taken to list everything."""
        ...

    def raise_window(self, control: Control) -> bool:
        """The control's window in front and its application active. False when that did
        not come about in about a second."""
        ...

    def press(self, control: Control) -> bool:
        """False: it is no longer that control, and nothing was sent. Pressing a field
        gives it the keyboard.

        Never sends late: when checking the control takes more than about a second it
        raises `TimeoutError` with nothing sent. So does `click_control`."""
        ...

    def click_control(self, control: Control, *, count: int, button: str) -> bool:
        """`click` at the control's centre, once it is certain that the control is what
        gets it. False, with nothing sent: its role, name or frame is no longer what
        `controls()` said, or the topmost thing at its centre, of any application, is
        neither the control nor something in it or around it. Nor is it the control when
        a control with another name is hit in it (a button in the middle of a row) or
        around it, or when what is hit is the whole window or application."""
        ...

    def displays(self) -> tuple[Display, ...]: ...
    def capture(self, long_edge: int) -> tuple[bytes, ...]:
        """One picture per display, in `displays()` order, taken together, each at most
        `long_edge` pixels on its longer side. An image file that loses nothing, so equal
        screens give equal bytes; the caller makes the JPEG.

        A driver may also have `capture_one(display: int, long_edge: int) -> bytes`, the
        picture of the display with that index alone; one without it is asked for all.
        `BatchRunner` calls either, too, for what is around a point."""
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

    def close(self) -> None:
        """Ends the threads `visible_controls` uses, without waiting for one still
        running. `Looker.close` calls it."""
        ...
