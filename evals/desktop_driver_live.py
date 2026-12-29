"""Does `MacDesktopDriver` really press, click and type, and does it notice a stuck app?

    python3 -m evals.desktop_driver_live

Needs a Mac, and Accessibility granted to whatever launches it (the terminal). It takes
the keyboard focus for a few seconds: do not type or click while it runs, or a check
fails because the runner saw you, which is the runner working.

Real: the driver, `BatchRunner`, macOS accessibility, the synthetic events, and an AppKit
window in another process (`evals/fixtures/desktop_window.py`) that logs what reached
it - every PASS on an input is that log and not the driver's own word. Not real: the
application. One small native window says nothing about a browser, an Electron app or a
long accessibility tree. `scroll`, `move`, right clicks and an `open` that succeeds are
not driven here. The numbers are the driver's own listing of every window, but only the
fixture's controls are given one, so that none can lead to another application; nothing
is drawn.

Checks 1-13 run on the main display. Then, on every active display in turn, a window of
its own gets a named press and a named double click, with the pointer parked beforehand on
another display, and a click by x, y and `display`.

It touches only its own window. Before every batch the window must be in front (one
attempt to bring it back), and before every click by coordinates it must be the topmost
thing at that point; otherwise the check is a FAIL and nothing is sent.
"""

from __future__ import annotations

import asyncio
import json
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any
from unittest import mock

from daemon.desktop import macos
from daemon.desktop.access import accessibility_trusted
from daemon.desktop.driver import UnknownApp
from daemon.desktop.marks import Marks
from daemon.desktop.plan import Chord, parse_batch
from daemon.desktop.runner import BatchRunner, Report
from evals.fixtures.desktop_window import BUTTONS, POINTER_ONLY, SECRET

TYPED = "안녕하세요 👍🏽 abc"
Frame = tuple[float, float, float, float]


class NotSafe(Exception):
    """Something other than the fixture would have received the input."""


class Fixture:
    def __init__(self, log: Path, at: tuple[int, int]) -> None:
        self.log = log
        script = Path(__file__).parent / "fixtures" / "desktop_window.py"
        self.process = subprocess.Popen(
            [sys.executable, str(script), "--log", str(log), "--at", *map(str, at)]
        )
        self.pid = self.process.pid

    def events(self, kind: str) -> list[dict[str, Any]]:
        if not self.log.exists():
            return []
        lines = self.log.read_text(encoding="utf-8").splitlines()
        return [event for event in map(json.loads, lines) if event["event"] == kind]

    def presses(self) -> list[str]:
        return [event["name"] for event in self.events("press")]

    def text(self) -> str | None:
        texts = self.events("text")
        return texts[-1]["value"] if texts else None

    def end(self) -> None:
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGCONT)  # a stopped process cannot tidy up
            self.process.kill()
        self.process.wait()


class Live:
    def __init__(self, driver: Any, fixture: Fixture) -> None:
        import ApplicationServices
        import Quartz

        self.ax, self.cg = ApplicationServices, Quartz
        self.driver, self.fixture = driver, fixture
        self.marks = Marks()
        self.runner = BatchRunner(driver, marks=self.marks)
        self.failed = 0

    def report(self, number: int | str, name: str, ok: bool, detail: str) -> None:
        self.failed += not ok
        print(f"{'PASS' if ok else 'FAIL'} {number}. {name} - {detail}", flush=True)

    def require_front(self) -> None:
        if self.driver.front().pid == self.fixture.pid:
            return
        app = self.ax.AXUIElementCreateApplication(self.fixture.pid)
        self.ax.AXUIElementSetAttributeValue(app, "AXFrontmost", True)
        time.sleep(0.5)
        if self.driver.front().pid != self.fixture.pid:
            raise NotSafe("fixture not in front")

    def pid_at(self, x: float, y: float) -> int:
        # Accessibility's own hit test, not the window list: the Dock keeps a full-screen
        # window that clicks pass through.
        system = self.ax.AXUIElementCreateSystemWide()
        error, element = self.ax.AXUIElementCopyElementAtPosition(system, x, y, None)
        if error:
            raise NotSafe(f"what is at that point is not known ({error})")
        return self.ax.AXUIElementGetPid(element, None)[1]

    def require_topmost(self, x: float, y: float) -> None:
        pid = self.pid_at(x, y)
        if pid != self.fixture.pid:
            raise NotSafe(f"process {pid} covers the fixture there")

    async def run(self, *steps: dict[str, Any]) -> Report:
        self.require_front()
        batch = parse_batch({"steps": [{"effect": "none", **step} for step in steps]})
        return await self.runner.run(batch, should_stop=lambda: False)

    def click_at(self, frame: Frame, display: int = 1) -> dict[str, Any]:
        """The step that clicks the middle of a frame, on that display's 0-1000 grid."""
        x, y = self.centre(frame)
        on = self.driver.displays()[display - 1]
        grid = {"x": round((x - on.x) * 1000 / on.w), "y": round((y - on.y) * 1000 / on.h)}
        return {"action": "click", **grid, **({"display": display} if display > 1 else {})}

    def numbers(self) -> dict[str, int]:
        """A new number for every control of the fixture and of nothing else, by name."""
        listed = self.driver.visible_controls(limit_seconds=1.0)
        ours = [control for control in listed if control.pid == self.fixture.pid]
        issued = self.marks.issue(ours, self.driver.displays())
        return {mark.control.name: mark.number for mark in issued}

    def centre(self, frame: Frame) -> tuple[int, int]:
        x, y, w, h = frame
        point = round(x + w / 2), round(y + h / 2)
        self.require_topmost(*point)
        return point

    def button(self, name: str) -> Frame:
        self.require_front()
        controls = self.driver.controls(self.driver.front())
        (found,) = [control for control in controls if control.name == name]
        return found.x, found.y, found.w, found.h

    def field(self, *, secure: bool) -> Frame:
        """`controls()` lists a field only by its name, and these have none, so the
        frame is asked for here."""
        app = self.ax.AXUIElementCreateApplication(self.fixture.pid)
        window = self.attribute(app, "AXFocusedWindow")
        for element in self.attribute(window, "AXChildren"):
            if self.attribute(element, "AXRole") == "AXTextField" and secure == (
                self.attribute(element, "AXSubrole") == "AXSecureTextField"
            ):
                return self.frame(element)
        raise NotSafe("the fixture has no such field")

    def window_frame(self) -> Frame:
        app = self.ax.AXUIElementCreateApplication(self.fixture.pid)
        return self.frame(self.attribute(app, "AXFocusedWindow"))

    def frame(self, element: Any) -> Frame:
        ax = self.ax
        _, at = ax.AXValueGetValue(
            self.attribute(element, "AXPosition"), ax.kAXValueCGPointType, None
        )
        _, size = ax.AXValueGetValue(self.attribute(element, "AXSize"), ax.kAXValueCGSizeType, None)
        return at.x, at.y, size.width, size.height

    def attribute(self, element: Any, name: str) -> Any:
        return self.ax.AXUIElementCopyAttributeValue(element, name, None)[1]

    def pointer(self) -> tuple[float, float]:
        at = self.cg.CGEventGetLocation(self.cg.CGEventCreate(None))
        return at.x, at.y


async def until(true: Callable[[], bool], seconds: float = 2.0) -> bool:
    """The fixture handles an event a moment after it was sent."""
    deadline = time.monotonic() + seconds
    while not true():
        if time.monotonic() > deadline:
            return False
        await asyncio.sleep(0.02)
    return True


def _said(report: Report) -> str:
    return f"stopped={report.stopped!r}, {report.text()!r}"


async def named_click(live: Live) -> tuple[bool, str]:
    before = live.pointer()
    report = await live.run({"action": "click", "name": "내보내기"})
    pressed = await until(lambda: live.fixture.presses() == ["내보내기"])
    after = live.pointer()
    how = report.outcomes[0].how if report.outcomes else ""
    ok = pressed and before == after and how == "accessibility"
    return ok, f"log {live.fixture.presses()}, pointer {before} -> {after}, {_said(report)}"


async def coordinate_click(live: Live) -> tuple[bool, str]:
    already = len(live.fixture.presses())
    step = live.click_at(live.button("저장"))
    before = live.pointer()
    report = await live.run(step)
    pressed = await until(lambda: live.fixture.presses()[already:] == ["저장"])
    after = live.pointer()
    returned = max(abs(before[0] - after[0]), abs(before[1] - after[1])) <= 2
    log = live.fixture.presses()[already:]
    return pressed and returned, f"log {log}, pointer {before} -> {after}, {_said(report)}"


async def typing(live: Live) -> tuple[bool, str]:
    step = live.click_at(live.field(secure=False))
    report = await live.run(step, {"action": "type", "text": TYPED})
    ok = await until(lambda: live.fixture.text() == TYPED)
    return ok and not report.stopped, f"field {live.fixture.text()!r}, {_said(report)}"


async def password_field(live: Live) -> tuple[bool, str]:
    step = live.click_at(live.field(secure=True))
    report = await live.run(step, {"action": "type", "text": "x"})
    await asyncio.sleep(0.5)  # long enough for a character that was sent to show
    arrived = live.fixture.events("secure")
    clicked = bool(report.outcomes) and report.outcomes[0].sent
    ok = clicked and report.stopped == "not_sent" and not report.outcomes[-1].sent and not arrived
    return ok, f"password field changes {len(arrived)}, {_said(report)}"


async def select_all(live: Live) -> tuple[bool, str]:
    focus = await live.run(live.click_at(live.field(secure=False)))
    if focus.stopped or live.fixture.text() == "z":
        return False, f"could not set up, {_said(focus)}"
    report = await live.run({"action": "press", "text": "cmd+a"}, {"action": "type", "text": "z"})
    ok = await until(lambda: live.fixture.text() == "z")
    return ok and not report.stopped, f"field {live.fixture.text()!r}, {_said(report)}"


async def own_input_is_not_the_owners(live: Live) -> tuple[bool, str]:
    driver = live.driver
    x, y = live.centre(live.field(secure=False))
    live.require_front()
    typed_before = len(live.fixture.events("text"))
    before = driver.owner_input()
    driver.click(x, y, count=1, button="left")
    readings = [driver.owner_input()]
    live.require_front()
    driver.chord(Chord(("primary",), "a"))
    readings.append(driver.owner_input())
    live.require_front()
    driver.type_text("z")
    readings.append(driver.owner_input())
    await asyncio.sleep(0.3)  # a counter could lag the events
    readings.append(driver.owner_input())
    arrived = await until(lambda: len(live.fixture.events("text")) > typed_before)
    ok = arrived and all(reading == before for reading in readings)
    return ok, f"before {before}, after each {readings}, input arrived {arrived}"


async def not_answering(live: Live) -> tuple[bool, str]:
    live.require_front()
    live.fixture.process.send_signal(signal.SIGSTOP)
    started = time.monotonic()
    batch = parse_batch({"steps": [{"action": "click", "effect": "none", "name": "내보내기"}]})
    report = await live.runner.run(batch, should_stop=lambda: False)
    took = time.monotonic() - started
    return report.stopped == "not_answering" and took < 3, f"{took:.2f} s, {_said(report)}"


async def list_of_controls(live: Live) -> tuple[bool, str]:
    live.require_front()
    front = live.driver.front()
    started = time.monotonic()
    controls = live.driver.controls(front)  # the menu bar's too
    took = time.monotonic() - started
    left, top, width, height = live.window_frame()
    labels = [label for label, _ in BUTTONS]
    buttons = [control for control in controls if control.name in labels]
    inside = all(
        left <= c.x and top <= c.y and c.x + c.w <= left + width and c.y + c.h <= top + height
        for c in buttons
    )
    names = [control.name for control in buttons]
    ok = (
        names == labels
        and inside
        and SECRET not in repr(controls)
        and front.window > 0
        and took < 1.5
    )
    among = f"{names} among {len(controls)}"
    return ok, f"{among}, inside the window {inside}, {took * 1000:.0f} ms, {front}"


async def named_click_by_pointer(live: Live) -> tuple[bool, str]:
    """The control offers no press, so the driver checks what is under its centre and
    then clicks there."""
    already = len(live.fixture.presses())
    before = live.pointer()
    real = live.driver.click_control
    with mock.patch.object(live.driver, "click_control", wraps=real) as checked:
        report = await live.run({"action": "click", "name": POINTER_ONLY})
    clicked = await until(lambda: live.fixture.presses()[already:] == [POINTER_ONLY])
    after = live.pointer()
    home = all(abs(a - b) <= 2 for a, b in zip(before, after, strict=True))
    log = live.fixture.presses()[already:]
    return clicked and home and checked.call_count == 1, (
        f"log {log}, click_control called {checked.call_count}, "
        f"pointer {before} -> {after}, {_said(report)}"
    )


async def open_refuses(live: Live) -> tuple[bool, str]:
    """The one name goes to the real `open`, which finds nothing; the path must not get
    that far."""
    answers = []
    with mock.patch.object(macos.subprocess, "run", wraps=subprocess.run) as ran:
        for name in ("definitely-not-an-app-zzz", "/definitely/not/a/path"):
            try:
                live.driver.open(name)
                answers.append("opened")
            except UnknownApp:
                answers.append("UnknownApp")
            answers.append(ran.call_count)
    return answers == ["UnknownApp", 1, "UnknownApp", 1], f"(answer, runs of open) {answers}"


async def named_on_this_display(live: Live, parked: tuple[int, int]) -> tuple[bool, str]:
    """Checks 1 and 2 without the grid: a named press, then a named double click."""
    live.cg.CGWarpMouseCursorPosition(parked)
    await asyncio.sleep(0.1)
    before = live.pointer()
    pressed = await live.run({"action": "click", "name": "내보내기"})
    first = await until(lambda: live.fixture.presses() == ["내보내기"])
    at = live.pointer()
    live.centre(live.button("저장"))  # nothing may cover it
    clicked = await live.run({"action": "double_click", "name": "저장"})
    second = await until(lambda: live.fixture.presses()[1:] == ["저장", "저장"])
    after = live.pointer()
    home = all(abs(a - b) <= 2 for a, b in zip((*before, *before), (*at, *after), strict=True))
    started = all(abs(a - b) <= 2 for a, b in zip(before, parked, strict=True))
    how = [outcome.how for report in (pressed, clicked) for outcome in report.outcomes]
    ok = first and second and home and started and how == ["accessibility", "pointer"]
    left, top, _, _ = live.window_frame()
    return ok, (
        f"window at ({left:.0f}, {top:.0f}), log {live.fixture.presses()}, "
        f"pointer {before} -> {at} -> {after}, {_said(pressed)}, {_said(clicked)}"
    )


async def marked_press(live: Live) -> tuple[bool, str]:
    already = len(live.fixture.presses())
    live.require_front()
    numbers = live.numbers()
    before = live.pointer()
    report = await live.run({"action": "click", "mark": numbers["공유"]})
    pressed = await until(lambda: live.fixture.presses()[already:] == ["공유"])
    after = live.pointer()
    how = [outcome.how for outcome in report.outcomes]
    ok = pressed and before == after and how == ["accessibility"]
    log = live.fixture.presses()[already:]
    return ok, f"log {log}, pointer {before} -> {after}, {_said(report)}"


async def stale_number(live: Live) -> tuple[bool, str]:
    already = len(live.fixture.presses())
    live.require_front()
    old = live.numbers()["공유"]
    new = live.numbers()["공유"]
    report = await live.run({"action": "click", "mark": old})
    await asyncio.sleep(0.5)  # long enough for a press that was sent to show
    log = live.fixture.presses()[already:]
    ok = report.stopped == "stale_picture" and not report.outcomes[0].sent and not log
    return ok, f"number {old} after {new} was given, log {log}, {_said(report)}"


async def raised_from_behind(live: Live) -> tuple[bool, str]:
    """A control only the pointer works on, listed before another window came over it: the
    click can reach it only if the window really comes to the front."""
    already = len(live.fixture.presses())
    live.require_front()
    number = live.numbers()[POINTER_ONLY]
    left, top, _, _ = live.window_frame()
    x, y, w, h = live.button(POINTER_ONLY)
    middle = round(x + w / 2), round(y + h / 2)
    log = live.fixture.log.with_name("over.jsonl")
    over = Fixture(log, (round(left), round(top)))
    try:
        if not await until(lambda: bool(over.events("ready")), 10):
            return False, "the second window did not open"
        await asyncio.sleep(0.5)
        covered = live.pid_at(*middle) == over.pid and live.driver.front().pid == over.pid
        if not covered:
            return False, "the second window did not cover the first; nothing was sent"
        before = live.pointer()
        batch = parse_batch({"action": "click", "effect": "none", "mark": number})
        with mock.patch.object(
            live.driver, "raise_window", wraps=live.driver.raise_window
        ) as raised:
            started = time.monotonic()
            report = await live.runner.run(batch, should_stop=lambda: False)
            took = time.monotonic() - started
        clicked = await until(lambda: live.fixture.presses()[already:] == [POINTER_ONLY])
        after = live.pointer()
        home = all(abs(a - b) <= 2 for a, b in zip(before, after, strict=True))
        front = live.driver.front().pid == live.fixture.pid
        ok = clicked and home and front and raised.call_count == 1 and not over.presses()
        return ok, (
            f"raised {raised.call_count}, in front after {front}, "
            f"log {live.fixture.presses()[already:]}, the other's {over.presses()}, "
            f"{took * 1000:.0f} ms, {_said(report)}"
        )
    finally:
        over.end()


async def point_on_this_display(live: Live, display: int) -> tuple[bool, str]:
    already = len(live.fixture.presses())
    step = live.click_at(live.button("취소"), display)
    before = live.pointer()
    report = await live.run(step)
    pressed = await until(lambda: live.fixture.presses()[already:] == ["취소"])
    after = live.pointer()
    home = all(abs(a - b) <= 2 for a, b in zip(before, after, strict=True))
    log = live.fixture.presses()[already:]
    return pressed and home, f"{step}, log {log}, pointer {before} -> {after}, {_said(report)}"


CHECKS = (
    # 6 last: it ends the fixture.
    (1, "a named click presses the button and leaves the pointer", named_click),
    (2, "a coordinate click lands and the pointer returns", coordinate_click),
    (3, "Korean, an emoji and Latin arrive as typed", typing),
    (4, "nothing is typed into a password field", password_field),
    (5, "cmd+a then a letter replaces the text", select_all),
    (7, "the driver's own input is not the owner's", own_input_is_not_the_owners),
    (8, "controls() has the four buttons and no password, quickly", list_of_controls),
    (9, "open refuses a path and a name that is nothing", open_refuses),
    (10, "a named control that offers no press is clicked", named_click_by_pointer),
    (11, "a control is pressed by its number and the pointer stays", marked_press),
    (12, "a number from an older look is refused", stale_number),
    (13, "a control in a window behind is clicked once it is raised", raised_from_behind),
    (6, "a stopped application is 'not answering' within 3 s", not_answering),
)


def displays(cg: Any) -> list[tuple[int, Frame]]:
    """(id, bounds) of each active display, in global points."""
    _, ids, _ = cg.CGGetActiveDisplayList(16, None, None)
    bounds = [(each, cg.CGDisplayBounds(each)) for each in ids]
    return [(i, (b.origin.x, b.origin.y, b.size.width, b.size.height)) for i, b in bounds]


def inside(frame: Frame, across: float, down: float) -> tuple[int, int]:
    x, y, width, height = frame
    return round(x + width * across), round(y + height * down)


async def on_a_window(driver: Any, log: Path, at: tuple[int, int], checks: Any) -> int:
    """Runs the checks against a window of their own; how many failed."""
    fixture = Fixture(log, at)
    live = None
    try:
        live = Live(driver, fixture)
        if not await until(lambda: bool(fixture.events("ready")), 10):
            live.report("-", "the fixture window opens", False, "it did not; nothing was sent")
            return live.failed
        await asyncio.sleep(0.5)
        for number, name, check in checks:
            try:
                ok, detail = await check(live)
            except Exception as error:  # one broken check must not hide the others
                ok, detail = False, f"{type(error).__name__}: {error}"
            live.report(number, name, ok, detail)
        return live.failed
    finally:
        fixture.end()
        if live is not None:
            live.runner.close()


async def main() -> int:
    if not accessibility_trusted():
        print("FAIL: this terminal has no Accessibility permission; nothing was run")
        return 1
    import Quartz as cg

    driver = macos.MacDesktopDriver()
    screens = displays(cg)
    main_display = cg.CGMainDisplayID()
    print(f"displays {screens}, main {main_display}")
    home = cg.CGEventGetLocation(cg.CGEventCreate(None))
    failed = 0
    try:
        with tempfile.TemporaryDirectory() as folder:
            (main_frame,) = [frame for each, frame in screens if each == main_display]
            at = inside(main_frame, 0.4, 0.4)
            failed += await on_a_window(driver, Path(folder) / "main.jsonl", at, CHECKS)
            for index, (each, frame) in enumerate(screens):
                _, other_frame = screens[(index + 1) % len(screens)]
                parked = inside(other_frame, 0.5, 0.9)
                check = partial(named_on_this_display, parked=parked)
                name = "named press and double click, pointer parked on another display"
                (number,) = [
                    d.index for d in driver.displays() if (d.x, d.y) == (frame[0], frame[1])
                ]
                point = partial(point_on_this_display, display=number)
                failed += await on_a_window(
                    driver,
                    Path(folder) / f"{each}.jsonl",
                    inside(frame, 0.4, 0.4),
                    (
                        (f"display {number}", name, check),
                        (f"display {number}", "x and y land on this display", point),
                    ),
                )
    finally:
        cg.CGWarpMouseCursorPosition(home)
    total = len(CHECKS) + 2 * len(screens)
    print(f"{total - failed} of {total} PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
