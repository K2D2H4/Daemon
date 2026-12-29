"""Runs a validated batch against a `DesktopDriver`: each step is sent at most once,
and the batch stops when the owner, the screen or the Mac says to.
docs/superpowers/specs/2026-12-29-desktop-control-design.md §2, §4 and §6.
"""

from __future__ import annotations

import asyncio
import logging
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from daemon.desktop.driver import Control, DesktopDriver, Front
from daemon.desktop.plan import GRID, Step, parse_chord

log = logging.getLogger(__name__)

_CLICKS = {
    # action -> (click count, button, what was done)
    "click": (1, "left", "clicked"),
    "double_click": (2, "left", "double-clicked"),
    "right_click": (1, "right", "right-clicked"),
}
_NEEDS_SAME_FRONT = frozenset({*_CLICKS, "move", "scroll", "press", "type"})
_KEYBOARD = frozenset({"press", "type"})

_REASONS = {
    "owner_spoke": "the owner spoke",
    "owner_took_over": "the owner is using the keyboard or mouse",
    "target_changed": "what the steps were aimed at changed",
    "not_answering": "the Mac did not answer in time",
    "failed": "the desktop driver failed",
}
_NAMES_LISTED, _NAME_CHARS = 12, 80


@dataclass(frozen=True, slots=True)
class StepOutcome:
    step: Step
    sent: bool
    how: str  # "accessibility" | "pointer" | "keyboard" | "open" | "wait" | ""
    note: str  # why not, when not sent; what was pressed, when it was
    # `how` on an outcome that was not sent: the input was handed to the driver and
    # no answer came back, so it may have arrived.


@dataclass(frozen=True, slots=True)
class Report:
    """What became of a batch. `stopped` is why it ended early:

    - "": it did not.
    - "owner_spoke": `should_stop` said so, before a step.
    - "owner_took_over": the owner typed or held a mouse button, before a step.
    - "target_changed": another window came in front, or the named control was no
      longer that control.
    - "not_sent": a step could not be sent (no one control by that name, no window
      in front, a password field, nothing by that name to open).
    - "not_answering": a driver call missed its deadline.
    - "failed": the driver raised something it should not have.
    """

    outcomes: tuple[StepOutcome, ...]
    stopped: str
    unsent: int  # steps after the stop that were never tried

    def text(self) -> str:
        """What the model reads."""
        lines = []
        for outcome in self.outcomes:
            if outcome.sent:
                prefix = "Sent"
            else:
                prefix = "Not confirmed" if outcome.how else "Not sent"
            lines.append(f"{prefix}: {outcome.note.rstrip('.')}.")
        if self.stopped:
            sent = sum(outcome.sent for outcome in self.outcomes)
            total = len(self.outcomes) + self.unsent
            if self.stopped == "not_sent":  # it is the last outcome
                reason = f"step {len(self.outcomes)} was not sent"
            else:
                reason = _REASONS[self.stopped]
            lines.append(
                f"Stopped: {reason}. {sent} of {total} steps were sent; "
                f"{self.unsent} {'was' if self.unsent == 1 else 'were'} not tried."
            )
        return "\n".join(lines)


class BatchRunner:
    def __init__(
        self,
        driver: DesktopDriver,
        *,
        call_timeout: float = 2.0,
        settle: float = 0.05,
        wait_seconds: float = 0.4,
    ) -> None:
        self._driver = driver
        self._call_timeout = call_timeout
        self._settle = settle
        self._wait_seconds = wait_seconds

    async def names(self, steps: Sequence[Step]) -> tuple[str | None, ...]:
        """The control each click would press right now, for `asks_first`. Sends
        nothing. All None when the Mac cannot say: `asks_first` then judges the name
        the model asked for."""
        nothing = (None,) * len(steps)
        if not any(step.action in _CLICKS and step.name is not None for step in steps):
            return nothing
        try:
            front = await self._call(self._driver.front)
            if not front.window:
                return nothing
            controls = await self._call(self._driver.controls, front)
        except Exception:
            log.warning("desktop: could not read the controls in front", exc_info=True)
            return nothing

        def pressed_by(step: Step) -> str | None:
            if step.action not in _CLICKS or step.name is None:
                return None
            matches = _matching(controls, step.name)
            return matches[0].name if len(matches) == 1 else None

        return tuple(pressed_by(step) for step in steps)

    async def run(self, steps: Sequence[Step], *, should_stop: Callable[[], bool]) -> Report:
        outcomes: list[StepOutcome] = []
        stopped = ""
        target: tuple[int, int] | None = None  # (pid, window) the batch is aimed at
        keys: int | None = None  # the owner's keyboard count that is not news

        for index, step in enumerate(steps):
            if index:
                await asyncio.sleep(self._settle)
            if should_stop():
                stopped = "owner_spoke"
                break

            sending = ""  # set just before an input is handed to the driver
            try:
                owner = await self._call(self._driver.owner_input)
                if keys is None:
                    keys = owner.keys
                if owner.button_down or owner.keys > keys:
                    stopped = "owner_took_over"
                    break

                front = None
                if step.action in _NEEDS_SAME_FRONT:
                    front = await self._call(self._driver.front)
                    if target is None:
                        target = (front.pid, front.window)
                    elif target != (front.pid, front.window):
                        stopped = "target_changed"
                        break

                if step.action == "wait":
                    await asyncio.sleep(self._wait_seconds)
                    outcomes.append(StepOutcome(step, True, "wait", "waited"))
                    target = None
                    continue

                how, act, note = await self._prepare(step, front)
                if act is None:
                    outcomes.append(StepOutcome(step, False, "", note))
                    stopped = "not_sent"
                    break
                sending = how
                try:
                    answer = await act()
                except LookupError:
                    if step.action != "open":
                        raise
                    missing = f"nothing called '{_shown(step.text or '')}' was found to open"
                    outcomes.append(StepOutcome(step, False, "", missing))
                    stopped = "not_sent"
                    break
                if answer is False:  # only `press` answers: it is not that control now
                    note = f"'{_shown(step.name or '')}' changed before it could be pressed"
                    outcomes.append(StepOutcome(step, False, "", note))
                    stopped = "target_changed"
                    break
                outcomes.append(StepOutcome(step, True, how, note))

                if step.action == "open":
                    target = None
                if step.action in _KEYBOARD and index + 1 < len(steps):
                    # Our own keystrokes must not read as the owner's.
                    keys = (await self._call(self._driver.owner_input)).keys
            except Exception as error:
                if isinstance(error, TimeoutError):
                    stopped, note = "not_answering", "the Mac did not answer in time"
                else:
                    log.warning("desktop: the driver failed on %s", step.action, exc_info=True)
                    stopped, note = "failed", f"the desktop driver failed: {_shown(str(error))}"
                if len(outcomes) == index:  # else this step is already reported
                    if sending:
                        note += "; this may or may not have happened, so do not repeat it"
                    outcomes.append(StepOutcome(step, False, sending, note))
                break

        return Report(tuple(outcomes), stopped, len(steps) - len(outcomes))

    async def _prepare(
        self, step: Step, front: Front | None
    ) -> tuple[str, Callable[[], Any] | None, str]:
        """(how, the one call that sends this step, what to say). With no call, the
        step is not to be sent and the text says why."""
        driver = self._driver

        def send(method: Callable[..., Any], *args: Any, **kwargs: Any) -> Callable[[], Any]:
            return lambda: self._call(method, *args, **kwargs)

        if step.action == "open":
            name = step.text or ""
            return "open", send(driver.open, name), f"opened '{_shown(name)}'"

        assert front is not None  # every other input is in `_NEEDS_SAME_FRONT`
        if step.action == "press":
            chord = parse_chord(step.text or "")
            return "keyboard", send(driver.chord, chord), f"pressed the keys {step.text}"
        if step.action == "type":
            if not front.window:
                return "", None, "no window in front"
            if await self._call(driver.focus_is_secure):
                return "", None, "a password field has the keyboard, and it is not typed into"
            text = step.text or ""
            # Typing takes as long as the text is long.
            budget = self._call_timeout + len(text) / 100
            act = send(driver.type_text, text, budget=budget)
            return "keyboard", act, f"typed {len(text)} characters"
        if step.action == "scroll":
            dy = step.dy or 0
            direction = "down" if dy >= 0 else "up"
            return "pointer", send(driver.scroll, dy), f"scrolled {direction} by {abs(dy)}"
        if step.action == "move":
            x, y = await self._point(step)
            return "pointer", send(driver.move, x, y), f"moved the pointer to ({step.x}, {step.y})"

        count, button, done = _CLICKS[step.action]
        why_not = ""
        if step.name is not None:
            if not front.window:
                return "", None, "no window in front"
            controls = await self._call(driver.controls, front)
            matches = _matching(controls, step.name)
            if len(matches) == 1:
                control = matches[0]
                if step.action == "click":
                    note = f"pressed '{_shown(control.name)}'"
                    return "accessibility", send(driver.press, control), note
                # A press is a plain click only; these need the pointer.
                width, height = await self._call(driver.screen)
                x = min(max(control.x + control.w // 2, 0), width - 1)
                y = min(max(control.y + control.h // 2, 0), height - 1)
                act_on = send(driver.click, x, y, count=count, button=button)
                return "pointer", act_on, f"{done} '{_shown(control.name)}'"
            if matches:
                why_not = (
                    f"{len(matches)} match '{_shown(step.name)}', so which one is meant "
                    "is not clear"
                )
            else:
                why_not = f"no control is named '{_shown(step.name)}'. {_found(controls)}"
        if step.x is None:
            return "", None, why_not
        x, y = await self._point(step)
        act_on = send(driver.click, x, y, count=count, button=button)
        return "pointer", act_on, f"{done} at ({step.x}, {step.y})"

    async def _point(self, step: Step) -> tuple[int, int]:
        """The model's 0-1000 grid to points on the main display."""
        assert step.x is not None and step.y is not None
        width, height = await self._call(self._driver.screen)
        return (
            min(max(round(step.x * width / GRID), 0), width - 1),
            min(max(round(step.y * height / GRID), 0), height - 1),
        )

    async def _call(
        self,
        method: Callable[..., Any],
        *args: Any,
        budget: float | None = None,
        **kwargs: Any,
    ) -> Any:
        """Every driver call: off the event loop, under a deadline (`call_timeout`
        unless `budget` says otherwise). A thread that misses it is abandoned, never
        joined."""
        return await asyncio.wait_for(
            asyncio.to_thread(method, *args, **kwargs),
            self._call_timeout if budget is None else budget,
        )


def _plain(name: str) -> str:
    return unicodedata.normalize("NFC", name.casefold()).strip()


def _matching(controls: Sequence[Control], name: str) -> list[Control]:
    wanted = _plain(name)
    return [control for control in controls if _plain(control.name) == wanted]


def _shown(text: str) -> str:
    """Screen text on one short line, so it cannot pose as a line of the report."""
    return " ".join(text.split())[:_NAME_CHARS]


def _found(controls: Sequence[Control]) -> str:
    names = list(dict.fromkeys(_shown(control.name) for control in controls))
    names = [name for name in names if name][:_NAMES_LISTED]
    return f"Found: {', '.join(names)}" if names else "No named controls were found"
