"""The one real `DesktopDriver`: macOS accessibility and synthetic input, through pyobjc.
docs/superpowers/specs/2026-12-29-desktop-control-design.md §4. Checked against a real
window by `evals/desktop_driver_live.py`.

Imports on Linux: every macOS import is inside `MacDesktopDriver.__init__`.

Two things about this process shape the calls below. It runs no AppKit run loop, so
`NSWorkspace.frontmostApplication` keeps answering with whatever was in front when it
was first asked; and the accessibility system-wide element answers "cannot complete"
for some applications (Slack), so the focus is asked of the application in front.
"""

from __future__ import annotations

import ctypes
import subprocess
import time
import unicodedata
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from daemon.desktop.driver import Control, Front, OwnerInput, UnknownApp
from daemon.desktop.plan import Chord

_CHUNK_UNITS = 20  # UTF-16 units; what one keyboard event carries reliably

_KEY_CODES = {
    # ANSI virtual key codes, HIToolbox/Events.h
    **{"a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9},
    **{"b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "o": 31, "u": 32},
    **{"i": 34, "p": 35, "l": 37, "j": 38, "k": 40, "n": 45, "m": 46},
    **{"1": 18, "2": 19, "3": 20, "4": 21, "6": 22, "5": 23, "9": 25, "7": 26, "8": 28, "0": 29},
    **{"=": 24, "-": 27, "]": 30, "[": 33, "'": 39, ";": 41, "\\": 42, ",": 43, "/": 44},
    **{".": 47, "`": 50},
    **{"enter": 36, "tab": 48, "space": 49, "backspace": 51, "escape": 53, "delete": 117},
    **{"home": 115, "pageup": 116, "end": 119, "pagedown": 121},
    **{"left": 123, "right": 124, "down": 125, "up": 126},
    **{"f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97, "f7": 98, "f8": 100},
    **{"f9": 101, "f10": 109, "f11": 103, "f12": 111},
}

_ROLES = {
    "AXButton": "button",
    "AXLink": "link",
    "AXCheckBox": "checkbox",
    "AXTab": "tab",
    "AXTabButton": "tab",
    "AXRadioButton": "radio",
    "AXMenuItem": "menuitem",
    "AXSwitch": "switch",
}
_SECURE = "AXSecureTextField"  # AppKit reports it as the subrole of an AXTextField

_FOLDERS = {
    name: name.capitalize() for name in ("desktop", "downloads", "documents", "pictures", "movies")
}

_WALK_SECONDS = 1.0  # no accessibility call of `controls()` starts later, whatever the budgets
_TREE_SECONDS = 5.0  # Notion took 2 to 2.5 s to list its controls once asked
_MOST_DISPLAYS = 16
_POINTER_LANDS, _CLICK_LANDS = 0.015, 0.030
_BETWEEN_CHUNKS = 0.005
_OPEN_SECONDS = 9.0  # inside the runner's own deadline for `open`

# AXError.h
_AX_INVALID_ELEMENT, _AX_CANNOT_COMPLETE = -25202, -25204
_AX_ACTION_UNSUPPORTED = -25206
_AX_NOTHING_THERE = frozenset({-25205, -25208, -25212})  # unsupported, not implemented, no value


def typing_chunks(text: str) -> list[str]:
    """Pieces of at most 20 UTF-16 units, cut only between graphemes. A grapheme longer
    than that is a piece of its own."""
    chunks: list[str] = []
    room = 0
    for grapheme in _graphemes(text):
        size = len(grapheme.encode("utf-16-le")) // 2
        if size > room:
            chunks.append("")
            room = _CHUNK_UNITS
        chunks[-1] += grapheme
        room -= size
    return chunks


def _graphemes(text: str) -> list[str]:
    graphemes: list[str] = []
    for char in text:
        if graphemes and _continues(graphemes[-1], char):
            graphemes[-1] += char
        else:
            graphemes.append(char)
    return graphemes


def _continues(grapheme: str, char: str) -> bool:
    """Whether `char` belongs to the grapheme before it. The cases that occur in what a
    person types, not all of UAX #29."""
    last = grapheme[-1]
    return (
        unicodedata.category(char) in ("Mn", "Me", "Mc")  # accents, variation selectors
        or char in "\u200c\u200d"
        or last == "\u200d"  # a joined emoji
        or "\U0001f3fb" <= char <= "\U0001f3ff"  # skin tones
        or "\U000e0020" <= char <= "\U000e007f"  # the tags of a subdivision flag
        or (_is_flag_half(char) and len(grapheme) == 1 and _is_flag_half(last))
        or (_is_jamo_tail(char) and unicodedata.name(last, "").startswith("HANGUL"))
        or (last == "\r" and char == "\n")
    )


def _is_flag_half(char: str) -> bool:
    return "\U0001f1e6" <= char <= "\U0001f1ff"


def _is_jamo_tail(char: str) -> bool:
    return "\u1160" <= char <= "\u11ff" or "\ud7b0" <= char <= "\ud7fb"


def key_code(key: str) -> int:
    """The virtual key code of a `plan.KEYS` entry on an ANSI keyboard."""
    try:
        return _KEY_CODES[key]
    except KeyError:
        raise LookupError(f"no key is called {key!r}") from None


def layout_key_code(key: str, layouts: Sequence[Mapping[int, str]]) -> int:
    """The key that types `key`, asking each layout (key code -> character) in turn;
    the ANSI one when none of them types it."""
    code = key_code(key)
    if len(key) > 1:
        return code
    for layout in layouts:
        for typed_by, char in layout.items():
            if char == key:
                return typed_by
    return code


def control_kind(role: Any, subrole: Any) -> str | None:
    """What a `Control` calls this element, or None for one that is not pressable."""
    if _SECURE in (role, subrole):
        return None
    return _ROLES.get(subrole) or _ROLES.get(role)


def control_name(title: Any, description: Any) -> str:
    for text in (title, description):
        if isinstance(text, str) and text.strip():
            return str(text)
    return ""


def control_from(
    ref: int, kind: str, name: str, position: tuple[float, float], size: tuple[float, float]
) -> Control:
    (x, y), (w, h) = position, size
    return Control(ref, kind, name, round(x), round(y), round(w), round(h))


class MacDesktopDriver:
    def __init__(
        self,
        *,
        node_budget: int = 4000,
        control_budget: int = 512,
        read_timeout: float = 0.24,
        press_timeout: float = 0.25,
    ) -> None:
        import ApplicationServices
        import objc
        import Quartz
        from AppKit import NSRunningApplication

        self._ax = ApplicationServices
        self._cg = Quartz
        self._pool = objc.autorelease_pool  # the runner's thread has none of its own
        self._running_app = NSRunningApplication
        self._node_budget = node_budget
        self._control_budget = control_budget
        self._press_timeout = press_timeout
        self._held: list[tuple[Any, Control]] = []  # what the last `controls()` returned
        self.controls_truncated = False
        self._asked_for_tree: dict[int, float] = {}  # pid -> until when it may be building

        # Set on the system-wide element, it is the timeout of every element here.
        system = self._ax.AXUIElementCreateSystemWide()
        self._ax.AXUIElementSetMessagingTimeout(system, read_timeout)

        # The only way from an accessibility window to its window number.
        bundle = objc.loadBundle(
            "HIServices",
            {},
            bundle_path="/System/Library/Frameworks/ApplicationServices.framework"
            "/Frameworks/HIServices.framework",
            scan_classes=False,
        )
        functions: dict[str, Any] = {}
        objc.loadBundleFunctions(
            bundle, functions, [("_AXUIElementGetWindow", b"i^{__AXUIElement=}o^I")]
        )
        self._window_number = functions["_AXUIElementGetWindow"]

        self._carbon = ctypes.CDLL("/System/Library/Frameworks/Carbon.framework/Carbon")
        self._cf = ctypes.CDLL(
            "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
        )
        self._declare_carbon()

        # Private, so that no modifier the owner is holding is on what is posted here.
        self._source = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStatePrivate)
        self._flags = {
            "primary": Quartz.kCGEventFlagMaskCommand,
            "meta": Quartz.kCGEventFlagMaskCommand,
            "ctrl": Quartz.kCGEventFlagMaskControl,
            "alt": Quartz.kCGEventFlagMaskAlternate,
            "shift": Quartz.kCGEventFlagMaskShift,
        }

    # -- looking ----------------------------------------------------------------

    def front(self) -> Front:
        with self._pool():
            pid = self._front_pid()
            running = self._running_app.runningApplicationWithProcessIdentifier_(pid)
            name = str(running.localizedName() or "") if running is not None else ""
            return Front(pid, name, self._focused_window_number(pid))

    def _front_pid(self) -> int:
        process, pid = (ctypes.c_uint32 * 2)(), ctypes.c_int32()
        error = self._carbon.GetFrontProcess(process)
        error = error or self._carbon.GetProcessPID(process, ctypes.byref(pid))
        if error:
            raise OSError(f"no application is in front ({error})")
        return pid.value

    def _focused_window_number(self, pid: int) -> int:
        app = self._ax.AXUIElementCreateApplication(pid)
        try:
            window = self._read(app, "AXFocusedWindow")
        except TimeoutError:
            # A stuck application still has a window in front, and saying "none" would
            # blame the wrong thing.
            return self._topmost_window_number(pid)
        if window is None:
            return 0
        error, number = self._window_number(window, None)
        return 0 if error else number

    def _topmost_window_number(self, pid: int) -> int:
        options = (
            self._cg.kCGWindowListOptionOnScreenOnly
            | self._cg.kCGWindowListExcludeDesktopElements
        )
        for window in self._cg.CGWindowListCopyWindowInfo(options, 0) or ():
            if window["kCGWindowOwnerPID"] == pid and window["kCGWindowLayer"] == 0:
                return int(window["kCGWindowNumber"])
        return 0

    def controls(self, front: Front) -> list[Control]:
        deadline = time.monotonic() + _WALK_SECONDS
        with self._pool():
            app = self._ax.AXUIElementCreateApplication(front.pid)
            if self._walk(app, deadline) and not self._held and not self.controls_truncated:
                # An Electron application says what can be pressed only once an assistive
                # tool has asked, and takes seconds over it: a later call finds them, and
                # until then an empty list is not the whole of the window.
                if front.pid not in self._asked_for_tree:
                    error = self._ax.AXUIElementSetAttributeValue(
                        app, "AXManualAccessibility", True
                    )
                    building = 0.0 if error else time.monotonic() + _TREE_SECONDS
                    self._asked_for_tree[front.pid] = building
                self.controls_truncated = time.monotonic() < self._asked_for_tree[front.pid]
        return [control for _, control in self._held]

    def _walk(self, app: Any, deadline: float) -> bool:
        """Fills `_held` and `controls_truncated`. False when there is no window."""
        self._held, self.controls_truncated = [], False
        window = self._read(app, "AXFocusedWindow")
        if window is None:
            return False
        queue = deque([window])
        unread = False  # an element that was never looked at properly
        silent = False
        for _ in range(self._node_budget):
            if (
                not queue
                or len(self._held) >= self._control_budget
                or time.monotonic() > deadline
            ):
                break
            try:
                unread |= not self._visit(queue.popleft(), queue, deadline)
            except TimeoutError:
                unread = silent = True
        if silent and not self._held:
            raise TimeoutError("the application did not answer for its controls")
        self.controls_truncated = unread or bool(queue)
        return True

    def _visit(self, element: Any, queue: deque[Any], deadline: float) -> bool:
        """False when the time ran out part-way through this element."""
        # Role first and alone: nothing else is asked of a password field.
        role, subrole = self._read_all(element, "AXRole", "AXSubrole")
        if role is None or _SECURE in (role, subrole):
            return True
        if control_kind(role, subrole) is not None:
            if time.monotonic() > deadline:
                return False
            control = self._describe(element, len(self._held))
            if control is not None:
                if time.monotonic() > deadline:
                    return False
                if self._can_press(element):
                    self._held.append((element, control))
            if role != "AXMenuItem":  # an open submenu hangs from its item
                return True
        if time.monotonic() > deadline:
            return False
        (children,) = self._read_all(element, "AXChildren")
        queue.extend(children or ())
        return True

    def _describe(self, element: Any, ref: int) -> Control | None:
        """The element as a `Control`, or None when it has no name or no frame."""
        role, subrole, title, description, position, size = self._read_all(
            element, "AXRole", "AXSubrole", "AXTitle", "AXDescription", "AXPosition", "AXSize"
        )
        kind, name = control_kind(role, subrole), control_name(title, description)
        if kind is None or not name or position is None or size is None:
            return None
        placed, point = self._ax.AXValueGetValue(position, self._ax.kAXValueCGPointType, None)
        sized, extent = self._ax.AXValueGetValue(size, self._ax.kAXValueCGSizeType, None)
        if not placed or not sized:
            return None
        return control_from(ref, kind, name, (point.x, point.y), (extent.width, extent.height))

    def _can_press(self, element: Any) -> bool:
        error, actions = self._ax.AXUIElementCopyActionNames(element, None)
        if error == _AX_CANNOT_COMPLETE:
            raise TimeoutError("the application did not answer for its actions")
        return not error and "AXPress" in (actions or ())

    def focus_is_secure(self) -> bool:
        with self._pool():
            app = self._ax.AXUIElementCreateApplication(self._front_pid())
            focused = self._read(app, "AXFocusedUIElement")
            if focused is None:
                return False
            return _SECURE in (self._read(focused, "AXRole"), self._read(focused, "AXSubrole"))

    def screen(self) -> tuple[int, int]:
        size = self._cg.CGDisplayBounds(self._cg.CGMainDisplayID()).size
        return round(size.width), round(size.height)

    def on_a_display(self, x: int, y: int) -> bool:
        cg = self._cg
        error, displays, _ = cg.CGGetActiveDisplayList(_MOST_DISPLAYS, None, None)
        if error:
            raise OSError(f"the displays could not be listed ({error})")
        return any(cg.CGRectContainsPoint(cg.CGDisplayBounds(each), (x, y)) for each in displays)

    def owner_input(self) -> OwnerInput:
        hardware = self._cg.kCGEventSourceStateHIDSystemState
        keys = self._cg.CGEventSourceCounterForEventType(hardware, self._cg.kCGEventKeyDown)
        held = self._cg.CGEventSourceButtonState(hardware, self._cg.kCGMouseButtonLeft)
        return OwnerInput(keys, bool(held))

    def _read(self, element: Any, attribute: str) -> Any:
        """None when there is nothing there; `TimeoutError` when the application does
        not answer."""
        for _ in range(2):  # an application nobody has asked before can miss the first
            error, value = self._ax.AXUIElementCopyAttributeValue(element, attribute, None)
            if error != _AX_CANNOT_COMPLETE:
                break
        else:
            raise TimeoutError(f"the application did not answer for {attribute}")
        if error and error not in _AX_NOTHING_THERE:
            raise OSError(f"accessibility error {error} for {attribute}")
        return value if not error else None

    def _read_all(self, element: Any, *attributes: str) -> list[Any]:
        """Several attributes in one round trip, None for each that is not there;
        `TimeoutError` when the application does not answer."""
        error, values = self._ax.AXUIElementCopyMultipleAttributeValues(
            element, attributes, 0, None
        )
        if error == _AX_CANNOT_COMPLETE:
            raise TimeoutError("the application did not answer")
        if error or values is None:
            return [None] * len(attributes)
        return [None if self._is_error(value) else value for value in values]

    def _is_error(self, value: Any) -> bool:
        ax = self._ax
        return (
            isinstance(value, ax.AXValueRef) and ax.AXValueGetType(value) == ax.kAXValueAXErrorType
        )

    # -- acting -----------------------------------------------------------------

    def press(self, control: Control) -> bool:
        if not 0 <= control.ref < len(self._held):
            return False
        element, _ = self._held[control.ref]
        with self._pool():
            self._ax.AXUIElementSetMessagingTimeout(element, self._press_timeout)
            if self._describe(element, control.ref) != control:
                return False
            error = self._ax.AXUIElementPerformAction(element, "AXPress")
        if error == _AX_CANNOT_COMPLETE:
            raise TimeoutError("the application did not answer the press")
        if error in (_AX_INVALID_ELEMENT, _AX_ACTION_UNSUPPORTED):
            return False
        if error:
            raise OSError(f"accessibility error {error} for the press")
        return True

    def move(self, x: int, y: int) -> None:
        # An event and not a warp: what is under the pointer has to notice it.
        self._post(self._mouse(self._cg.kCGEventMouseMoved, (x, y), self._cg.kCGMouseButtonLeft))

    def click(self, x: int, y: int, *, count: int, button: str) -> None:
        cg = self._cg
        if button == "right":
            which, down, up = (
                cg.kCGMouseButtonRight,
                cg.kCGEventRightMouseDown,
                cg.kCGEventRightMouseUp,
            )
        else:
            which, down, up = (
                cg.kCGMouseButtonLeft,
                cg.kCGEventLeftMouseDown,
                cg.kCGEventLeftMouseUp,
            )
        # Every event exists before the first is sent, so a down is never without its up.
        pairs = []
        for number in range(1, count + 1):
            pair = [self._mouse(kind, (x, y), which) for kind in (down, up)]
            for event in pair:
                cg.CGEventSetIntegerValueField(event, cg.kCGMouseEventClickState, number)
            pairs.append(pair)
        home = cg.CGEventGetLocation(cg.CGEventCreate(None))
        try:
            cg.CGWarpMouseCursorPosition((x, y))
            time.sleep(_POINTER_LANDS)
            for pressed, released in pairs:
                try:
                    self._post(pressed)
                finally:
                    self._post(released)
            time.sleep(_CLICK_LANDS)
        finally:
            cg.CGWarpMouseCursorPosition(home)

    def _mouse(self, kind: int, point: tuple[int, int], button: int) -> Any:
        return self._made(self._cg.CGEventCreateMouseEvent(self._source, kind, point, button))

    def scroll(self, dy: int) -> None:
        # A positive wheel turns the content down, which is scrolling up.
        cg = self._cg
        self._post(
            self._made(
                cg.CGEventCreateScrollWheelEvent(self._source, cg.kCGScrollEventUnitPixel, 1, -dy)
            )
        )

    def chord(self, chord: Chord) -> None:
        flags = 0
        for modifier in chord.modifiers:
            flags |= self._flags[modifier]
        command = bool(flags & self._cg.kCGEventFlagMaskCommand)
        code = layout_key_code(chord.key, self._layouts(command) if len(chord.key) == 1 else ())
        pressed, released = (self._key(code, down, flags) for down in (True, False))
        try:
            self._post(pressed)
        finally:
            self._post(released)

    def type_text(self, text: str) -> None:
        for chunk in typing_chunks(text):
            units = len(chunk.encode("utf-16-le")) // 2
            pressed, released = (self._key(0, down) for down in (True, False))
            for event in (pressed, released):
                self._cg.CGEventKeyboardSetUnicodeString(event, units, chunk)
            try:
                self._post(pressed)
            finally:
                self._post(released)
            time.sleep(_BETWEEN_CHUNKS)

    def _key(self, code: int, down: bool, flags: int = 0) -> Any:
        return self._made(self._cg.CGEventCreateKeyboardEvent(self._source, code, down), flags)

    def _made(self, event: Any, flags: int = 0) -> Any:
        """The event with exactly these modifiers. A source remembers the last ones it
        posted: without this, text typed after cmd+a arrives as Command shortcuts."""
        if event is None:
            raise OSError("macOS would not make the input event")
        cg = self._cg
        # What an arrow or a function key carries by itself.
        own = cg.CGEventGetFlags(event) & (
            cg.kCGEventFlagMaskSecondaryFn | cg.kCGEventFlagMaskNumericPad
        )
        cg.CGEventSetFlags(event, own | flags)
        return event

    def _post(self, event: Any) -> None:
        # The session tap and not the HID one: an event posted there is counted in the
        # HID state, and `owner_input` would read our own typing as the owner's.
        self._cg.CGEventPost(self._cg.kCGSessionEventTap, event)

    def open(self, name: str) -> None:
        if "/" in name or name.strip().startswith((".", "~")):
            raise UnknownApp(name)  # an application by its name, never a path
        folder = _FOLDERS.get(name.strip().casefold())
        target = [str(Path.home() / folder)] if folder else ["-a", name]
        try:
            done = subprocess.run(
                ["/usr/bin/open", *target], capture_output=True, timeout=_OPEN_SECONDS
            )
        except subprocess.TimeoutExpired:
            raise TimeoutError("`open` did not finish") from None
        if done.returncode:
            raise UnknownApp(name)

    # -- the keyboard layout ----------------------------------------------------

    def _declare_carbon(self) -> None:
        """Not in pyobjc: the text input source functions and `UCKeyTranslate`."""
        pointer, carbon = ctypes.c_void_p, self._carbon
        carbon.TISCopyCurrentKeyboardLayoutInputSource.restype = pointer
        carbon.TISCopyCurrentKeyboardLayoutInputSource.argtypes = []
        carbon.TISGetInputSourceProperty.restype = pointer
        carbon.TISGetInputSourceProperty.argtypes = [pointer, pointer]
        carbon.LMGetKbdType.restype = ctypes.c_uint8
        carbon.UCKeyTranslate.argtypes = [
            pointer,
            ctypes.c_uint16,
            ctypes.c_uint16,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_ulong,
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.c_uint16),
        ]
        self._cf.CFDataGetBytePtr.restype = pointer
        self._cf.CFDataGetBytePtr.argtypes = [pointer]
        self._cf.CFRelease.argtypes = [pointer]

    def _layouts(self, command: bool) -> list[dict[int, str]]:
        """What each key types on the active layout: plain, and with Command held, which
        is where a Korean layout keeps its Latin letters. The one the chord uses comes
        first. Empty when the layout cannot be read."""
        # The *layout* source: an input method such as 2-Set Korean has no key map itself.
        source = self._carbon.TISCopyCurrentKeyboardLayoutInputSource()
        if not source:
            return []
        try:
            wanted = ctypes.c_void_p.in_dll(self._carbon, "kTISPropertyUnicodeKeyLayoutData")
            data = self._carbon.TISGetInputSourceProperty(source, wanted)
            if not data:
                return []
            keys = self._cf.CFDataGetBytePtr(data)
            with_command = 1  # cmdKey >> 8
            states = (with_command, 0) if command else (0, with_command)
            return [self._layout(keys, state) for state in states]
        finally:
            self._cf.CFRelease(source)

    def _layout(self, keys: int, modifiers: int) -> dict[int, str]:
        press, no_dead_keys = 0, 1
        keyboard = self._carbon.LMGetKbdType()
        layout = {}
        for code in range(_KEY_CODES["`"] + 1):  # above it are the keypad and named keys
            dead, length = ctypes.c_uint32(), ctypes.c_ulong()
            chars = (ctypes.c_uint16 * 4)()
            error = self._carbon.UCKeyTranslate(
                *(keys, code, press, modifiers, keyboard, no_dead_keys),
                *(ctypes.byref(dead), len(chars), ctypes.byref(length), chars),
            )
            if not error and length.value == 1:
                layout[code] = chr(chars[0])
        return layout
