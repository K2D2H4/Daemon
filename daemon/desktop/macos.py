"""The one real `DesktopDriver`: macOS accessibility and synthetic input, through pyobjc.
docs/superpowers/specs/2026-12-29-desktop-control-design.md §4. Checked against a real
window by `evals/desktop_driver_live.py`.

Imports on Linux: every macOS import is inside `MacDesktopDriver.__init__`.

Two things about this process shape the calls below. It runs no AppKit run loop, so
`NSWorkspace.frontmostApplication` keeps answering with whatever was in front when it
was first asked; and the accessibility system-wide element answers "cannot complete"
for some applications (Slack), so the focus is asked of the application in front.

What is in a field is never read. `AXValue` is asked only of an `AXStaticText` whose value
cannot be set - a label, already visible on the screen the model is shown - and only to
name that text or the row or cell it is in. Never of a text field, text area, search
field, combo box, password field or anything else that can be edited. A file in a Finder
list has its name in such a field, so there `AXFilename` is read, which only a file has.
"""

from __future__ import annotations

import ctypes
import math
import subprocess
import time
import unicodedata
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple

from daemon.desktop.driver import Control, Front, OwnerInput, UnknownApp
from daemon.desktop.plan import Chord

Frame = tuple[float, float, float, float]  # x, y, width, height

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
    "AXMenuBarItem": "menu",
    "AXMenuButton": "menu",
    "AXPopUpButton": "popup",
    "AXComboBox": "combobox",
    "AXSwitch": "switch",
    "AXDisclosureTriangle": "disclosure",
    "AXTextField": "field",
    "AXTextArea": "field",
    "AXSearchField": "field",
    "AXCell": "cell",
    "AXRow": "row",
    "AXOutlineRow": "row",
    "AXStaticText": "text",
    "AXImage": "image",
}
_ONLY_IF_PRESSED = frozenset({"text", "image"})
"""Controls only when they offer a press; otherwise content."""
_NAMED_INSIDE = frozenset({"row", "cell"})
"""Lists name these by the text in them."""
_TYPED_IN = frozenset({"field", "combobox"})
_HOLDS_EVERYTHING = frozenset(
    {"AXWindow", "AXSheet", "AXDrawer", "AXApplication", "AXSystemWide", "AXUnknown"}
)
"""What answers for a point where nothing says what is there."""
_VALUE_CHARS = 80
_ROW_LOOKS = 12  # elements of a row looked at for its name
_HOLDS_MORE = frozenset({"menuitem", "menu", "popup", "combobox", "cell", "row", "tab"})
"""Controls with others inside, such as an open menu. The rest are not looked into."""
_HANGS_OUTSIDE = frozenset({"AXMenu", "AXPopover", "AXSheet"})
"""Not confined to the window or the scroll area they were opened from."""
_FACTS = (
    *("AXTitle", "AXDescription", "AXTitleUIElement", "AXHelp", "AXPlaceholderValue"),
    *("AXPosition", "AXSize", "AXEnabled", "AXHidden", "AXChildren"),
)
_CHROMIUM = frozenset(
    {
        "com.google.Chrome",
        "org.chromium.Chromium",
        "com.microsoft.edgemac",
        "com.brave.Browser",
        "company.thebrowser.Browser",
    }
)
_SECURE = "AXSecureTextField"  # AppKit reports it as the subrole of an AXTextField

_FOLDERS = {
    name: name.capitalize() for name in ("desktop", "downloads", "documents", "pictures", "movies")
}

_WALK_SECONDS = 1.0  # no accessibility call of `controls()` starts later, whatever the budgets
_ACT_SECONDS = 1.0  # `press` and `click_control` send nothing later; the runner waits 2 s
_TREE_SECONDS = 5.0  # applications took 2 to 3 s over their tree once asked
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
    """What a `Control` calls this element, or None for one that never is one."""
    if _SECURE in (role, subrole):
        return None
    return _ROLES.get(subrole) or _ROLES.get(role)


def control_name(*texts: Any) -> str:
    for text in texts:
        if isinstance(text, str) and text.strip():
            return str(text)
    return ""


def may_read_value(role: Any, subrole: Any, settable: bool) -> bool:
    """Whether `AXValue` may be asked for: a label, and nothing that can be edited."""
    return role == "AXStaticText" and subrole != _SECURE and not settable


def name_from_text(text: Any) -> str:
    """One line of at most 80 characters."""
    return " ".join(text.split())[:_VALUE_CHARS].strip() if isinstance(text, str) else ""


def control_from(
    ref: int,
    kind: str,
    name: str,
    position: tuple[float, float],
    size: tuple[float, float],
    pressable: bool = True,
) -> Control:
    (x, y), (w, h) = position, size
    return Control(ref, kind, name, round(x), round(y), round(w), round(h), pressable)


def tree_switch(bundle_id: str, electron: bool) -> str | None:
    """The attribute that makes this application describe its web content. None for all
    others: AXEnhancedUserInterface disturbs how some native ones place their windows."""
    if electron:
        return "AXManualAccessibility"
    return "AXEnhancedUserInterface" if bundle_id in _CHROMIUM else None


def overlap(one: Frame, other: Frame) -> Frame:
    """What two frames share; without width or height when nothing."""
    x, y = max(one[0], other[0]), max(one[1], other[1])
    right = min(one[0] + one[2], other[0] + other[2])
    bottom = min(one[1] + one[3], other[1] + other[3])
    return x, y, max(right - x, 0), max(bottom - y, 0)


def has_size(frame: Frame) -> bool:
    return frame[2] > 0 and frame[3] > 0


def can_be_clicked(frame: Frame, screens: Sequence[Frame], clip: Frame | None) -> bool:
    """Whether its centre is on a display and not scrolled out of `clip`."""
    x, y = frame[0] + frame[2] / 2, frame[1] + frame[3] / 2
    middle = (x - 0.5, y - 0.5, 1, 1)
    shown = any(has_size(overlap(middle, screen)) for screen in screens)
    return has_size(frame) and shown and (clip is None or has_size(overlap(middle, clip)))


class _Node(NamedTuple):
    element: Any
    clip: Frame | None  # the window and the scroll areas it is in
    inside: Control | None  # the control it is in
    is_window: bool = False
    typed: bool = False  # in a combo box, where a text may be what was typed
    again: bool = False  # it did not answer the first time


class _Held(NamedTuple):
    element: Any
    control: Control
    typed: bool  # as in `_Node`


class _OutOfTime(Exception):
    """The call under way has used its time; nothing more is asked or sent."""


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
        self._held: list[_Held] = []  # what the last `controls()` returned
        self.controls_truncated = self.controls_unread = False
        self._deadline = math.inf  # of the call under way
        self._seen: dict[int, float] = {}  # pid -> until when it may be building its tree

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
            if running is not None and pid not in self._seen:
                self._ask_for_tree(pid, running)
            return Front(pid, name, self._focused_window_number(pid))

    def _ask_for_tree(self, pid: int, running: Any) -> None:
        """Electron and Chromium describe their content only to an assistive tool that
        asks, and take seconds over it, so they are asked when they first come forward.
        Never switched off again: the owner wants these applications operable."""
        location = running.bundleURL()
        path = Path(str(location.path())) if location is not None else Path()
        electron = (path / "Contents/Frameworks/Electron Framework.framework").is_dir()
        switch = tree_switch(str(running.bundleIdentifier() or ""), electron)
        until = 0.0
        if switch is not None:
            app = self._ax.AXUIElementCreateApplication(pid)
            _, already = self._ax.AXUIElementCopyAttributeValue(app, switch, None)
            if not already:
                # Chrome answers "not implemented" and does it, so an error says nothing.
                error = self._ax.AXUIElementSetAttributeValue(app, switch, True)
                if error == _AX_CANNOT_COMPLETE:
                    return  # still launching; asked again at the next look
                until = time.monotonic() + _TREE_SECONDS
        self._seen[pid] = until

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
        self._held, self.controls_truncated, self.controls_unread = [], False, False
        self._deadline = time.monotonic() + _WALK_SECONDS
        try:
            with self._pool():
                self._walk(self._ax.AXUIElementCreateApplication(front.pid))
        finally:
            self._deadline = math.inf
        if time.monotonic() < self._seen.get(front.pid, 0.0):
            # Its tree is still being built, though its menu bar may be there already.
            self.controls_truncated = True
        return [held.control for held in self._held]

    def _walk(self, app: Any) -> None:
        """The focused window breadth-first, then the menu bar, into `_held`."""
        window = self._read(app, "AXFocusedWindow")
        if window is None:
            return
        screens = self._displays()
        queue = deque([_Node(window, None, None, is_window=True)])
        menus, silent, unread = True, False, False
        try:
            for _ in range(self._node_budget):
                if not queue and menus:
                    menus = False
                    bar = self._read(app, "AXMenuBar")
                    if bar is not None:
                        queue.append(_Node(bar, None, None))
                if not queue or len(self._held) >= self._control_budget:
                    break
                node = queue.popleft()
                try:
                    self._visit(node, queue, screens)
                except TimeoutError:
                    silent = True
                    if node.again:
                        unread = True
                    else:  # a sleeping application stalls once and is quick after
                        queue.append(node._replace(again=True))
        except (_OutOfTime, TimeoutError):
            self.controls_truncated = True
        if silent and not self._held:
            raise TimeoutError("the application did not answer for its controls")
        self.controls_unread |= unread
        self.controls_truncated |= unread or menus or bool(queue)

    def _visit(self, node: _Node, queue: deque[_Node], screens: Sequence[Frame]) -> None:
        element, clip, inside = node.element, node.clip, node.inside
        # Role first and alone: nothing else is asked of a password field.
        role, subrole = self._read_all(element, "AXRole", "AXSubrole")
        if role is None or _SECURE in (role, subrole):
            return
        facts = self._facts(element)
        frame = facts["frame"]
        sized = frame is not None and has_size(frame)
        if facts["AXHidden"]:
            return
        if sized and not any(has_size(overlap(frame, screen)) for screen in screens):
            return
        if role == "AXMenu" and not sized:  # a closed menu
            return
        # Any other element without a size is not listed but is looked into: web pages
        # wrap visible things in boxes of no height. In Slack 54 of 158 buttons, links and
        # the like were visible inside one (2026-12-29).
        kind = control_kind(role, subrole)
        typed = node.typed or kind == "combobox"
        if kind is not None:
            if sized and can_be_clicked(frame, screens, clip):
                control = self._describe(element, len(self._held), kind, facts, not node.typed)
                # A row and the text in it are one thing to the owner, and so are a row
                # and its other columns - but not when only the inner one can be pressed.
                part = inside is not None and control is not None and (
                    (control.name == inside.name and (inside.pressable or not control.pressable))
                    or (kind == "cell" and not control.pressable)
                )
                if control is not None and not part:
                    self._held.append(_Held(element, control, node.typed))
                    inside = control
            if kind not in _HOLDS_MORE:
                return
        if role in _HANGS_OUTSIDE:
            clip = None
        elif (role == "AXScrollArea" or node.is_window) and sized:
            clip = frame if clip is None else overlap(frame, clip)
        queue.extend(
            _Node(child, clip, inside, typed=typed) for child in facts["AXChildren"] or ()
        )

    def _facts(self, element: Any) -> dict[str, Any]:
        facts = dict(zip(_FACTS, self._read_all(element, *_FACTS), strict=True))
        facts["frame"] = self._frame(facts["AXPosition"], facts["AXSize"])
        return facts

    def _frame(self, position: Any, size: Any) -> Frame | None:
        if position is None or size is None:
            return None
        placed, point = self._ax.AXValueGetValue(position, self._ax.kAXValueCGPointType, None)
        sized, extent = self._ax.AXValueGetValue(size, self._ax.kAXValueCGSizeType, None)
        if not placed or not sized:
            return None
        return point.x, point.y, extent.width, extent.height

    def _describe(
        self, element: Any, ref: int, kind: str, facts: Mapping[str, Any], may_read: bool
    ) -> Control | None:
        """The element as a `Control`; None when it has no name or no frame, is disabled,
        or is content that offers no press. Without `may_read` no text names it."""
        enabled, frame = facts["AXEnabled"], facts["frame"]
        if frame is None or (enabled is not None and not enabled):
            return None
        name = control_name(facts["AXTitle"], facts["AXDescription"])
        if not name:
            label = facts["AXTitleUIElement"]
            called = self._read_all(label, "AXTitle") if label is not None else ()
            name = control_name(*called, facts["AXHelp"], facts["AXPlaceholderValue"])
        if not name and kind in _NAMED_INSIDE:
            name = self._name_inside(facts["AXChildren"] or (), may_read)
        if not name and not (kind == "text" and may_read):
            return None
        pressable = self._can_focus(element) if kind == "field" else self._can_press(element)
        if not pressable and kind in _ONLY_IF_PRESSED:
            return None
        name = name or self._label_text(element)
        if not name:
            return None
        return control_from(ref, kind, name, frame[:2], frame[2:], pressable)

    def _name_inside(self, children: Sequence[Any], may_read: bool) -> str:
        """The first label or file name among what a row or cell holds. Not from inside
        a field, whose text is what was typed, nor from what can be pressed itself: that is
        a control of its own, and the row's middle is somewhere else."""
        queue = deque(children)
        for _ in range(_ROW_LOOKS):
            if not queue:
                break
            element = queue.popleft()
            role, subrole = self._read_all(element, "AXRole", "AXSubrole")
            if role is None or _SECURE in (role, subrole):
                continue
            kind, name = control_kind(role, subrole), ""
            if role == "AXTextField":
                name = name_from_text(*self._read_all(element, "AXFilename"))
            elif kind is not None and kind not in _ONLY_IF_PRESSED | _NAMED_INSIDE:
                continue
            elif kind is not None and self._can_press(element):
                continue
            elif kind == "text":
                name = self._label_text(element) if may_read else ""
            else:
                queue.extend(self._read_all(element, "AXChildren")[0] or ())
            if name:
                return name
        return ""

    def _label_text(self, element: Any) -> str:
        role, subrole = self._read_all(element, "AXRole", "AXSubrole")
        if role != "AXStaticText":
            return ""
        settable = self._can_set(element, "AXValue")
        if settable is None or not may_read_value(role, subrole, settable):
            return ""
        return name_from_text(*self._read_all(element, "AXValue"))

    def _can_press(self, element: Any) -> bool:
        self._in_time()
        error, actions = self._ax.AXUIElementCopyActionNames(element, None)
        if error == _AX_CANNOT_COMPLETE:
            raise TimeoutError("the application did not answer for its actions")
        return not error and "AXPress" in (actions or ())

    def _can_focus(self, element: Any) -> bool:
        return bool(self._can_set(element, "AXFocused"))

    def _can_set(self, element: Any, attribute: str) -> bool | None:
        """None when the application gives an error for an answer."""
        self._in_time()
        error, settable = self._ax.AXUIElementIsAttributeSettable(element, attribute, None)
        if error == _AX_CANNOT_COMPLETE:
            raise TimeoutError(f"the application did not answer for {attribute}")
        return bool(settable) if not error else None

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
        return any(
            left <= x < left + width and top <= y < top + height
            for left, top, width, height in self._displays()
        )

    def _displays(self) -> list[Frame]:
        error, displays, _ = self._cg.CGGetActiveDisplayList(_MOST_DISPLAYS, None, None)
        if error:
            raise OSError(f"the displays could not be listed ({error})")
        bounds = [self._cg.CGDisplayBounds(each) for each in displays]
        return [(b.origin.x, b.origin.y, b.size.width, b.size.height) for b in bounds]

    def owner_input(self) -> OwnerInput:
        hardware = self._cg.kCGEventSourceStateHIDSystemState
        keys = self._cg.CGEventSourceCounterForEventType(hardware, self._cg.kCGEventKeyDown)
        held = self._cg.CGEventSourceButtonState(hardware, self._cg.kCGMouseButtonLeft)
        return OwnerInput(keys, bool(held))

    def _read(self, element: Any, attribute: str) -> Any:
        """None when there is nothing there; `TimeoutError` when the application does
        not answer."""
        for _ in range(2):  # an application nobody has asked before can miss the first
            self._in_time()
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
        self._in_time()
        error, values = self._ax.AXUIElementCopyMultipleAttributeValues(
            element, attributes, 0, None
        )
        if error == _AX_CANNOT_COMPLETE:
            raise TimeoutError("the application did not answer")
        if error or values is None:
            # Whatever was in it is missing from the list.
            self.controls_truncated = self.controls_unread = True
            return [None] * len(attributes)
        return [None if self._is_error(value) else value for value in values]

    def _in_time(self) -> None:
        if time.monotonic() > self._deadline:
            raise _OutOfTime

    @contextmanager
    def _acting(self) -> Iterator[None]:
        """Bounds what `press` and `click_control` do before they send. By the time the
        runner stops waiting, the owner may have spoken or moved on."""
        self._deadline = time.monotonic() + _ACT_SECONDS
        try:
            with self._pool():
                yield
        except _OutOfTime:
            raise TimeoutError("the application took too long to answer") from None
        finally:
            self._deadline = math.inf

    def _is_error(self, value: Any) -> bool:
        ax = self._ax
        return (
            isinstance(value, ax.AXValueRef) and ax.AXValueGetType(value) == ax.kAXValueAXErrorType
        )

    # -- acting -----------------------------------------------------------------

    def _as_it_is(self, element: Any, ref: int, may_read: bool) -> Control | None:
        """The held element described again."""
        self._ax.AXUIElementSetMessagingTimeout(element, self._press_timeout)
        kind = control_kind(*self._read_all(element, "AXRole", "AXSubrole"))
        if kind is None:
            return None
        return self._describe(element, ref, kind, self._facts(element), may_read)

    def press(self, control: Control) -> bool:
        if not 0 <= control.ref < len(self._held):
            return False
        element, _, typed = self._held[control.ref]
        with self._acting():
            if self._as_it_is(element, control.ref, not typed) != control:
                return False
            self._in_time()
            if control.role == "field":  # pressing one is putting the keyboard in it
                error = self._ax.AXUIElementSetAttributeValue(element, "AXFocused", True)
            else:
                error = self._ax.AXUIElementPerformAction(element, "AXPress")
        if error == _AX_CANNOT_COMPLETE:
            raise TimeoutError("the application did not answer the press")
        if error in (_AX_INVALID_ELEMENT, _AX_ACTION_UNSUPPORTED):
            return False
        if error:
            raise OSError(f"accessibility error {error} for the press")
        return True

    def click_control(self, control: Control, *, count: int, button: str) -> bool:
        if not 0 <= control.ref < len(self._held):
            return False
        element = self._held[control.ref].element
        with self._acting():
            hit = self._under(control)
            if hit is None or not self._is_the_control(element, hit, control):
                return False
            # All of that took time, so what is there is asked again, last.
            still = self._under(control)
            if still is None or not self._ax.CFEqual(still, hit):
                return False
            self._in_time()
            self.click(*control.centre, count=count, button=button)
        return True

    def _under(self, control: Control) -> Any:
        """The topmost thing at the control's centre, of any application; None for none."""
        self._in_time()
        system = self._ax.AXUIElementCreateSystemWide()
        error, hit = self._ax.AXUIElementCopyElementAtPosition(system, *control.centre, None)
        if error == _AX_CANNOT_COMPLETE:
            raise TimeoutError("what is at that point did not answer")
        return hit if not error else None

    def _is_the_control(self, element: Any, hit: Any, control: Control) -> bool:
        """Whether `element` still is `control` and a click on `hit` is a click on it:
        `hit` is it, or something in it or around it that is not a control of its own.
        What cannot be read is taken to be one."""
        if self._pid(hit) != self._pid(element):
            return False
        path = self._path(element, hit)
        within = path is not None
        if path is None:
            path = self._path(hit, element)
            if path is None:
                return False
            path = [hit, *path]
        roles = [self._read_all(each, "AXRole", "AXSubrole") for each in path]
        if any(role is None for role, _ in roles) or (
            not within and roles[0][0] in _HOLDS_EVERYTHING
        ):
            return False
        kinds = [control_kind(*each) for each in roles]
        # In something that is typed in, a text may be what was typed: titles only.
        typed = self._held[control.ref].typed or control.role in _TYPED_IN
        may_read = not typed and _TYPED_IN.isdisjoint(kinds)
        now = self._as_it_is(element, control.ref, may_read)
        # Whether it can be pressed may change: the pointer does not depend on it.
        if now is None or replace(now, pressable=control.pressable) != control:
            return False
        others = list(zip(path, kinds, strict=True))
        for each, kind in others if within else others[:1]:
            other = kind and self._describe(
                each, control.ref, kind, self._facts(each), may_read
            )
            # Text or a column in a row is part of it unless it can be pressed.
            part = within and kind in _ONLY_IF_PRESSED | _NAMED_INSIDE
            if other and other.name != control.name and (other.pressable or not part):
                return False
        return True

    def _pid(self, element: Any) -> int:
        error, pid = self._ax.AXUIElementGetPid(element, None)
        if error:
            raise OSError(f"accessibility error {error} for the process of an element")
        return pid

    def _path(self, outer: Any, inner: Any) -> list[Any] | None:
        """What leads from `outer`, itself left out, down to `inner`; None when `inner`
        is not in it."""
        path: list[Any] = []
        while inner is not None:
            if self._ax.CFEqual(outer, inner):
                return path[::-1]
            path.append(inner)
            inner = self._read_all(inner, "AXParent")[0]
        return None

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
