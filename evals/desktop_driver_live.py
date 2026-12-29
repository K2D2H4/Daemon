"""Does `MacDesktopDriver` really press, click and type, and does it notice a stuck app?

    python3 -m evals.desktop_driver_live

Needs a Mac, and Accessibility granted to whatever launches it (the terminal). It takes
the keyboard focus for a few seconds: do not type or click while it runs, or a check
fails because the runner saw you, which is the runner working.

Real: the driver, `BatchRunner`, macOS accessibility, the synthetic events, and an AppKit
window in another process (`evals/fixtures/desktop_window.py`) that logs what reached
it - every PASS on an input is that log and not the driver's own word. Not real: the
application. One small native window says nothing about a browser, an Electron app or a
long accessibility tree. `open`, `scroll`, `move`, double and right clicks are not
driven here.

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
from pathlib import Path
from typing import Any

from daemon.desktop.access import accessibility_trusted
from daemon.desktop.plan import Chord, parse_batch
from daemon.desktop.runner import BatchRunner, Report
from evals.fixtures.desktop_window import BUTTONS, SECRET

TYPED = "안녕하세요 👍🏽 abc"
Frame = tuple[float, float, float, float]


class NotSafe(Exception):
    """Something other than the fixture would have received the input."""


class Fixture:
    def __init__(self, log: Path) -> None:
        self.log = log
        script = Path(__file__).parent / "fixtures" / "desktop_window.py"
        self.process = subprocess.Popen([sys.executable, str(script), "--log", str(log)])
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
        self.runner = BatchRunner(driver)
        self.failed = 0

    def report(self, number: int, name: str, ok: bool, detail: str) -> None:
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

    def require_topmost(self, x: float, y: float) -> None:
        # Accessibility's own hit test, not the window list: the Dock keeps a full-screen
        # window that clicks pass through.
        system = self.ax.AXUIElementCreateSystemWide()
        error, element = self.ax.AXUIElementCopyElementAtPosition(system, x, y, None)
        if error:
            raise NotSafe(f"what is at that point is not known ({error})")
        _, pid = self.ax.AXUIElementGetPid(element, None)
        if pid != self.fixture.pid:
            raise NotSafe(f"process {pid} covers the fixture there")

    async def run(self, *steps: dict[str, Any]) -> Report:
        self.require_front()
        batch = parse_batch({"steps": [{"effect": "none", **step} for step in steps]})
        return await self.runner.run(batch, should_stop=lambda: False)

    def click_at(self, frame: Frame) -> dict[str, Any]:
        """The step that clicks the middle of a frame, on the runner's 0-1000 grid."""
        x, y = self.centre(frame)
        width, height = self.driver.screen()
        return {"action": "click", "x": round(x * 1000 / width), "y": round(y * 1000 / height)}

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
        """`controls()` leaves text fields out, so the frame is asked for here."""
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
    controls = live.driver.controls(front)
    took = time.monotonic() - started
    left, top, width, height = live.window_frame()
    inside = all(
        left <= c.x and top <= c.y and c.x + c.w <= left + width and c.y + c.h <= top + height
        for c in controls
    )
    names = [control.name for control in controls]
    ok = (
        names == [label for label, _ in BUTTONS]
        and inside
        and SECRET not in repr(controls)
        and front.window > 0
        and took < 1.5
    )
    return ok, f"{names}, inside the window {inside}, {took * 1000:.0f} ms, {front}"


CHECKS = (
    # 7 and 8 before 6, which ends the fixture.
    (1, "a named click presses the button and leaves the pointer", named_click),
    (2, "a coordinate click lands and the pointer returns", coordinate_click),
    (3, "Korean, an emoji and Latin arrive as typed", typing),
    (4, "nothing is typed into a password field", password_field),
    (5, "cmd+a then a letter replaces the text", select_all),
    (7, "the driver's own input is not the owner's", own_input_is_not_the_owners),
    (8, "controls() is the four buttons, quickly", list_of_controls),
    (6, "a stopped application is 'not answering' within 3 s", not_answering),
)


async def main() -> int:
    if not accessibility_trusted():
        print("FAIL: this terminal has no Accessibility permission; nothing was run")
        return 1
    from daemon.desktop.macos import MacDesktopDriver

    with tempfile.TemporaryDirectory() as folder:
        fixture = Fixture(Path(folder) / "log.jsonl")
        live = None
        try:
            live = Live(MacDesktopDriver(), fixture)
            home = live.pointer()
            if not await until(lambda: bool(fixture.events("ready")), 10):
                print("FAIL: the fixture window did not open; nothing was run")
                return 1
            await asyncio.sleep(0.5)
            for number, name, check in CHECKS:
                try:
                    ok, detail = await check(live)
                except Exception as error:  # one broken check must not hide the others
                    ok, detail = False, f"{type(error).__name__}: {error}"
                live.report(number, name, ok, detail)
            live.cg.CGWarpMouseCursorPosition(home)
        finally:
            fixture.end()
            if live is not None:
                live.runner.close()
    print(f"{len(CHECKS) - live.failed} of {len(CHECKS)} PASS")
    return 1 if live.failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
