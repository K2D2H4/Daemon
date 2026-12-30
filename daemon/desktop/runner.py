"""Runs a validated batch against a `DesktopDriver`: each step is sent at most once,
and the batch stops when the owner, the screen or the Mac says to.
docs/superpowers/specs/2026-12-29-desktop-control-design.md §2, §4 and §6.

The order within a step is the safety property: find what the step is aimed at, then
look at the window and the owner again, then ask `should_stop`, then send - with
nothing awaited between that question and the send.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import unicodedata
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

from daemon.desktop.driver import Control, DesktopDriver, Display, Front, UnknownApp
from daemon.desktop.marks import Marks, Seen, StaleMark, UnknownMark
from daemon.desktop.plan import GRID, Step, asks_first, parse_chord
from daemon.desktop.stills import PATCH_SHARE, Frame, difference, long_edge, one_picture, patch

log = logging.getLogger(__name__)

_CLICKS = {
    # action -> (click count, button, what was done)
    "click": (1, "left", "clicked"),
    "double_click": (2, "left", "double-clicked"),
    "right_click": (1, "right", "right-clicked"),
}
_NEEDS_SAME_FRONT = frozenset({*_CLICKS, "move", "scroll", "press", "type"})
_TYPED_IN = frozenset({"field", "combobox"})  # the roles that take text
_HOLDERS = frozenset({"row", "cell", "text", "image"})  # what is in one may not be listed

_REASONS = {
    "owner_spoke": "the owner spoke",
    "owner_took_over": "the owner is using the keyboard or mouse",
    "target_changed": "what the steps were aimed at changed",
    "stale_picture": "the number was not on the newest pictures",
    "not_answering": "the Mac did not answer in time",
    "failed": "something failed on this machine",
}
_NAMES_LISTED, _NAME_CHARS = 12, 80
_NEAR = 160  # points from a control to a point that carries its name
# Points from a control to a point that came with its number and a name nothing has. Live
# (run 10) such points were 1, 8, 11 and 13 beside the button, and once 142.
_BESIDE = 16
_MOST_CHANGED = 2  # times in a row that a point is not sent because the screen there changed
# What `stopped` says of the last outcome, and not of what came after it.
_THIS_STEP = frozenset({"not_sent", "misaimed", "picture_changed", "repeated"})
_SAME_PLACE = 8  # points between two clicks that are one
_MISSED = ": no control there on the pictures"
_NOTHING = "no visible change on that display — do not assume it worked"
_NOT_NEAR = "the screen changed, though not right around the click"
_NEWER = "newer pictures of the screens were taken before this could be"
_SEGMENT_CHARS = 200
_OPEN_SECONDS = 10.0  # an application may take this long to launch
_MAYBE = "; this may or may not have happened, so do not repeat it"


class _NeverStarted(TimeoutError):
    """The deadline passed while the call was still queued, so it was withdrawn."""


class _Refused(Exception):
    """A step that is not to be sent: (`Report.stopped`, what to say)."""


@dataclass(frozen=True, slots=True)
class _Aim:
    """Where a click went, to see afterwards what it did there."""

    action: str
    point: tuple[int, int]
    area: Frame  # around it, and all of the control: a text may stand far from its middle
    display: Display
    before: bytes  # that display just before a bare point, or as the look showed it


@dataclass(frozen=True, slots=True)
class StepOutcome:
    step: Step
    sent: bool
    how: str  # "accessibility" | "pointer" | "keyboard" | "open" | "wait" | ""
    note: str  # why not, when not sent; what was pressed, when it was
    # `how` on an outcome that was not sent: the input was handed to the driver and
    # no answer came back, so it may have arrived.
    aim: _Aim | None = None  # of a click, until `judged`
    did_nothing: bool = False  # anywhere on its display, by the look after it


@dataclass(frozen=True, slots=True)
class Report:
    """What became of a batch. `stopped` is why it ended early:

    - "": it did not.
    - "owner_spoke": `should_stop` said so.
    - "owner_took_over": the owner typed or held a mouse button.
    - "target_changed": another window came in front, or the named control was no
      longer that control, or something else was over it.
    - "stale_picture": the number a step named is not on the newest look; nothing was
      sent for that step.
    - "not_sent": a step could not be sent (no one control by that name, no window
      in front, a window that would not come to the front, a display that is not
      connected, nothing by that name to open).
    - "misaimed": the pictures show something else where a named point is, or more than
      one control that it could mean; or a number is not on what came with it.
    - "picture_changed": where a bare point is, the screen is not what the model was
      shown any more; or there was a newer look before a click on a point went out, or what
      a click is on by now needs a yes that was not asked for.
    - "repeated": the step is a click that has just been sent and changed nothing.
    - "not_answering": a driver call missed its deadline, or an earlier one that did
      has still not returned.
    - "failed": the driver or `should_stop` raised something it should not have.

    Long typing can stop part-way, for any of the reasons above: its outcome is then
    sent, and says how far it got.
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
            if self.stopped in _THIS_STEP:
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
        marks: Marks | None = None,
    ) -> None:
        self._driver = driver
        self._marks = marks
        self._call_timeout = call_timeout
        self._settle = settle
        self._wait_seconds = wait_seconds
        self._abandoned: Future[Any] | None = None  # a call that overran
        self._changed = 0  # points in a row not sent because the screen there had changed
        self._aim: _Aim | None = None  # of the step being sent
        self._clicked_in: tuple[int, int] | None = None  # the window its point is in
        self._given = Seen()  # by the look the model was last given, not the newest taken
        self._asked = False  # whether the owner has said yes to what is being sent
        # Clicks that changed nothing: those the model has been told of, and the latest
        # batch's, which may well press one button twice.
        self._idle: list[_Aim] = []
        self._idle_now: list[_Aim] = []
        self._idle_on: tuple[bytes, ...] = ()  # the pictures they were found on
        self._outcomes: list[StepOutcome] = []  # of the latest batch
        self._keys: int | None = None  # the owner's keyboard count when that batch began
        self._was_front: tuple[int, int] | None = None  # the window it was last aimed at
        # The runner's own, so that no other work in the daemon can hold an input
        # back until after the last `should_stop()`.
        self._worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="desktop-driver"
        )

    def close(self) -> None:
        """Ends the driver thread without waiting for a call still running."""
        self._worker.shutdown(wait=False, cancel_futures=True)

    async def names(self, steps: Sequence[Step]) -> tuple[str | None, ...]:
        """The control each click would press right now, for `asks_first`. Sends
        nothing. None for a name the Mac cannot look up: `asks_first` then judges the
        name the model asked for."""

        nothing = self.names_seen(steps)
        if self._hung() or not any(self._looked_up(step) for step in steps):
            return nothing
        try:
            front = await self._call(self._driver.front)
            if not front.window:
                return nothing
            controls = await self._call(self._driver.controls, front)
        except Exception:
            log.warning("desktop: could not read the controls in front", exc_info=True)
            return nothing

        def pressed_by(step: Step, seen: str | None) -> str | None:
            if not self._looked_up(step):
                return seen
            matches = _matching(controls, step.name)
            return _taken(matches[0], self.seen()) if len(matches) == 1 else None

        return tuple(map(pressed_by, steps, nothing))

    def names_seen(self, steps: Sequence[Step]) -> tuple[str | None, ...]:
        """What each click is on, for those that the newest look settles: the control it will
        press, or the one its point is on."""

        def name(step: Step) -> str | None:
            try:
                control = self._decided(step)
            except (StaleMark, UnknownMark, _Refused):  # it will not be sent
                return None
            if control is not None:
                return _taken(control, self.seen())
            return _judged_at(step, self.seen()) if step.action in _CLICKS else None

        return tuple(map(name, steps))

    def misaimed(self, steps: Sequence[Step], strict: bool = False) -> str:
        """Why one of these will not be sent for where its named point or its number is, or "".
        `strict`: as for `read`."""
        for step in steps:
            try:
                self._decided(step, strict=strict)
            except (StaleMark, UnknownMark):
                continue
            except _Refused as refused:
                return refused.args[1]
        return ""

    def not_on_theirs(self, steps: Sequence[Step], changes: int) -> str:
        """Why a click on a point among these is not to be asked about, or "": the newest look is
        not the one it was decided on, by `changes` or because the model was not given it."""
        given = not self._given.displays or self._given is self.seen()
        points = any(
            step.action in _CLICKS and step.mark is None and step.x is not None for step in steps
        )
        return _NEWER if points and not (given and self.changes == changes) else ""

    def read(self, steps: Sequence[Step], strict: bool = False) -> tuple[Step, ...]:
        """Each click as it is settled from here on. The name is what it claims to press, and a
        number counts only when its label is that name, or when no listed control has the name:
        with one other of that name, the step is that one. So a number that came with a name and a
        point is forgotten, and the step is the named point, when the number was never given out,
        when its label is not the name, or when the point is on another control of that name or
        clearly nearer to it. An old number stays: its point may be on the older picture too.
        `strict`: for a yes to what was held, a number counts only when its label is the name,
        whatever else has that name or does not."""
        return tuple(self._read(step, strict) for step in steps)

    def _read(self, step: Step, strict: bool = False) -> Step:
        seen = self.seen()
        if step.mark is None or step.name is None:
            return _on_its_display(step, seen)
        try:
            control = self._marked(step.mark)
        except StaleMark:
            return step
        except UnknownMark:
            control = None
        if step.beside is None:
            called = strict or control is None or _is_called(control, step.name, seen)
            return step if called else _by_its_name(step, control, seen)
        x, y, display = step.beside
        point = replace(step, mark=None, beside=None, x=x, y=y, display=display)
        if control is None:
            return _on_its_display(point, seen)
        on_its = point
        if display is None and (its := _display_of(step, seen)) != 1:
            on_its = replace(point, display=its)  # on the picture with the number
        if _is_called(control, step.name, seen):
            return on_its if _picks_another(on_its, control, seen) else step
        # A number of another name lends its display only where that name is, or nowhere is.
        near = _where_named(point, seen)
        if near and (on_its.display or 1) not in near:
            on_its = _on_its_display(point, seen)
        return _by_its_number(on_its, step, control, seen)

    async def unfound(self, steps: Sequence[Step]) -> str:
        """Why a click by a bare name among these cannot be sent right now, or "": the owner is
        not asked about what a yes could not press."""
        bare = [step for step in steps if self._looked_up(step) and step.x is None]
        if self._hung() or not bare:
            return ""
        try:
            front = await self._call(self._driver.front)
            if not front.window:
                return "no window in front"
            controls = await self._call(self._driver.controls, front)
        except Exception:
            log.warning("desktop: could not read the controls in front", exc_info=True)
            return ""
        found = (self._by_its_name(step, controls) for step in bare)
        return next((each for each in found if isinstance(each, str)), "")

    def has_newest(self) -> bool:
        """Whether the pictures the model was last given are those of the newest look."""
        return self._given is self.seen()

    def wrong_number(self, step: Step, seen: Seen) -> str:
        """Why a click by a number on that look is not to be sent, or "": for one that waited,
        before `aim_again` gives it the number and the name of the control."""
        control = _aimed_at(step, seen) if step.mark is not None else None
        return "" if control is None else _not_that(step, control, self.seen(), waited=True)

    def has_old_number(self, steps: Sequence[Step]) -> bool:
        """Whether a step names a number that is not on the newest look."""
        for step in steps:
            if step.mark is not None:
                try:
                    self._marked(step.mark)
                except (StaleMark, UnknownMark):
                    return True
        return False

    async def front(self) -> tuple[int, int] | None:
        """(pid, window) of what is in front, or None when the Mac does not say."""
        try:
            front = await self._call(self._driver.front)
        except Exception:
            log.warning("desktop: could not read what is in front", exc_info=True)
            return None
        return front.pid, front.window

    def new_request(self) -> None:
        """The owner asked for something new: what became of earlier clicks is over."""
        self._changed = 0
        self._idle, self._idle_now, self._idle_on = [], [], ()

    def allow_again(self) -> None:
        """The latest batch has been refused once already: its clicks are not, too."""
        self._idle_now = []

    async def judged(self, report: Report) -> Report:
        """The same, with what each click did by a look that has been taken since: when not
        one pixel around it is different, it says so. When nothing else on its display is
        either, the click is remembered for as long as that stays so: a count may be far from
        its "+", and the next of a list may have come to the same place, looking the same."""
        seen, outcomes = self.seen(), []
        earlier, on = (self._idle, self._idle_now), self._idle_on  # a new request drops them
        self._idle_on = seen.pictures
        for clicks in earlier:
            clicks[:] = [
                each
                for each in clicks
                if await self._is_as_before(each, on[each.display.index - 1], seen) == _NOTHING
            ]
        for outcome in report.outcomes:
            aim, outcome = outcome.aim, replace(outcome, aim=None)
            same = ""
            if outcome.sent and aim is not None:
                same = await self._is_as_before(aim, aim.before, seen)
            if same:
                note = outcome.note
                joined = f"{note}, and " if _MISSED in note else f"{note}: "
                # A change somewhere else on the display is a press that worked.
                outcome = replace(outcome, note=f"{joined}{same}", did_nothing=same == _NOTHING)
            if same == _NOTHING and self._idle_on is seen.pictures:  # or a new request began
                self._idle_now.append(replace(aim, before=b""))
            outcomes.append(outcome)
        self._outcomes = outcomes
        return replace(report, outcomes=tuple(outcomes))

    async def _is_as_before(self, aim: _Aim, before: bytes, seen: Seen) -> str:
        """What to say of a click by the look `seen`, or "" when it changed something near it."""
        index = aim.display.index - 1
        if seen.displays[index : index + 1] != (aim.display,) or index >= len(seen.pictures):
            return ""
        now = seen.pictures[index]
        try:
            if await self._call(difference, before, now, aim.display, aim.area):
                return ""
            # Not one pixel either: the digit a "+" counts up is fewer than a spinner's.
            elsewhere = await self._call(difference, before, now) > 0
        except Exception:
            log.warning("desktop: could not compare the screen after a click", exc_info=True)
            return ""
        return _NOT_NEAR if elsewhere else _NOTHING

    def _aimed(self, step: Step, point: tuple[int, int], control: Control | None = None) -> None:
        """Notes where a click is going. `_Refused` when it was just there and did nothing."""
        for idle in self._idle:
            if idle.action == step.action and math.dist(idle.point, point) <= _SAME_PLACE:
                self._idle.remove(idle)
                raise _Refused(
                    "repeated",
                    "this click was just sent and changed nothing. Choose something else from "
                    "the pictures",
                )
        seen, area = self.seen(), patch(point)
        if control is not None:
            area = _around(area, (control.x, control.y, control.w, control.h))
        for display, picture in zip(seen.displays, seen.pictures, strict=False):
            if _within(point, (display.x, display.y, display.w, display.h)):
                self._aim = _Aim(step.action, point, area, display, picture)

    @property
    def changes(self) -> int:
        """How many looks there have been: another number, and `seen` is another one."""
        return 0 if self._marks is None else self._marks.changes

    def given(self, seen: Seen) -> None:
        """The model has the pictures of that look now, and its points are on them."""
        self._given = seen

    def seen(self) -> Seen:
        """What the newest look found, for `aim_again` after a newer one."""
        return Seen() if self._marks is None else self._marks.seen

    def same_control(self, click: Step, target: Step, same_point: bool = False) -> bool:
        """Whether `target`, where a text is to go, is on the newest look the control that
        `click` is on. A point is on the smallest control around it, labels and pictures
        aside: the button inside a field is not the field. With `same_point` the click came
        with the target's point too. The model is often off with it, so on no control at all
        it still means the one clicked, if that takes text."""
        seen = self.seen()
        clicked = _aimed_at(click, seen)
        if clicked is None or (click.mark is None and seen.unread):
            return False  # another by that name may be among what was not listed
        if target.name is not None and _plain(target.name) != _plain(clicked.name):
            return False
        if target.mark is not None or target.name is not None:
            return _aimed_at(target, seen) == clicked
        number = target.display or (_display_of(click, seen) if same_point else None) or 1
        if number > len(seen.displays) or target.x is None or target.y is None:
            return False
        point = _on_display(target.x, target.y, seen.displays[number - 1])
        around = [
            control
            for control in seen.controls
            if control.role not in ("text", "image")
            and _within(point, (control.x, control.y, control.w, control.h))
            and (not control.shown or any(_within(point, part) for part in control.shown))
        ]
        on = min(around, key=lambda each: each.w * each.h, default=None)
        return on == clicked or (same_point and on is None and clicked.role in _TYPED_IN)

    async def aim_again(
        self, steps: Sequence[Step], seen: Seen
    ) -> tuple[tuple[Step, ...], tuple[int, int]] | Control | None:
        """`steps` begin with a click that was decided on the look that found `seen`: the
        same with that click on what its control is on the newest look, by its number or, when
        it came with a point, by its whole name and that, and the
        window it is in, if it surely is the same control. The control it was aimed at when that
        is not there any more as it was; None when there is no telling, or when its window is
        behind another and was not the one the last `run` ended in: nothing changed then.
        What the click is aimed at is settled on `seen` alone, whatever is in front by now. It
        must be there still: its window in front and listed to the end, its name, role and
        frame the same, and no other of that name and role in the window, then or now. The
        frame, because what a press opens inside the window can have a button of the same name."""
        click, newest = steps[0], self.seen()
        if _is_named_point(click) and self._given.displays and self._given is not seen:
            return None  # the model's point is on other pictures than those of `seen`
        aimed = _aimed_at(click, seen)
        if aimed is None or not aimed.name.strip():
            return None
        window = (aimed.pid, aimed.window)
        if not aimed.window or (click.mark is None and seen.unread):
            return None  # another by that name may be among what was not listed
        front = await self.front()
        if front is None:
            return None
        if front != window:
            return aimed if window == self._was_front else None
        if window in newest.unread:
            return None

        def alike(controls: Sequence[Control]) -> list[Control]:
            return [
                control
                for control in _matching(controls, aimed.name)
                if (control.pid, control.window, control.role) == (*window, aimed.role)
            ]

        then, now = alike(seen.controls), alike(newest.controls)
        if then != [aimed]:
            return None
        if [replace(control, ref=aimed.ref) for control in now] != then:
            return aimed
        numbers = [mark.number for mark in newest.numbered if mark.control == now[0]]
        if not numbers:
            return None
        if _is_named_point(click):  # the point stays, to say how far it was off
            click = replace(click, name=aimed.name)
            if _aimed_at(click, newest) != now[0]:
                return None
        else:
            click = replace(click, mark=numbers[0], name=aimed.name)
        return (click, *steps[1:]), front

    def acted_on(self, report: Report) -> tuple[str, int | None]:
        """(action, display) of the last step that did something, or that the screen changed
        under: the display it was on, or None when that is not known."""
        acted = [
            each.step
            for each in report.outcomes
            if ((each.sent or each.how) and each.how != "wait")
            or (report.stopped == "picture_changed" and each is report.outcomes[-1])
        ]
        if not acted:
            return "wait", None
        step, seen = acted[-1], self.seen()
        if step.action == "open":
            return step.action, None
        at_a_point = step.action in (*_CLICKS, "move", "scroll")
        if at_a_point and step.mark is None and step.x is not None:
            return step.action, step.display or 1  # one it was moved to is near it
        try:
            aimed = self._decided(step)
        except (StaleMark, UnknownMark, _Refused):
            aimed = None
        here = [aimed] if aimed is not None else [
            control for control in seen.controls
            if (control.pid, control.window) == self._was_front
        ]
        for display in seen.displays:
            frame = (display.x, display.y, display.w, display.h)
            if here and _within(here[0].centre, frame):
                return step.action, display.index
        return step.action, None

    async def is_as_it_was(self, seen: Seen, display: int | None) -> bool:
        """Whether not one pixel of that display (None: of any) is different now from the look
        `seen`. A screen that cannot be compared is taken to be the same."""
        shown = dict(enumerate(seen.pictures, start=1))
        if display is not None:
            shown = {display: shown[display]} if display in shown else {}

        def differs() -> bool:
            return any(
                difference(picture, one_picture(self._driver, number, long_edge(picture)))
                for number, picture in shown.items()
            )

        try:
            return not await self._call(differs)
        except Exception:
            log.warning("desktop: could not compare the screen with a look", exc_info=True)
            return True

    def so_far(self) -> Report:
        """What the latest batch has done, for one that was cancelled."""
        return Report(tuple(self._outcomes), "", 0)

    async def run(
        self,
        steps: Sequence[Step],
        *,
        should_stop: Callable[[], bool],
        front: tuple[int, int] | None = None,
        before: Sequence[StepOutcome] = (),
        changes: int | None = None,
        asked: bool = False,
    ) -> Report:
        """`front`: the (pid, window) the batch is meant for; by default, whichever is in
        front when it begins. `before`: these steps go on with the latest batch, which
        came this far; the report is then of all of it. `changes`: the look the steps were
        decided on, by default the newest; a point means nothing on another. `asked`: the
        owner has said yes to these steps. Without it none is sent that `asks_first`."""
        self._asked = asked
        changes = self.changes if changes is None else changes
        outcomes = self._outcomes = list(before)
        self._was_front = None
        if not before:
            self._idle, self._idle_now = [*self._idle, *self._idle_now], []
        if self._hung():
            # Its input may still arrive; nothing is sent on top of it.
            return Report(tuple(outcomes), "not_answering", len(steps))
        stopped = ""
        target = front  # (pid, window) the batch is aimed at
        keys = self._keys if before else None

        for index, step in enumerate(steps):
            if index:
                await asyncio.sleep(self._settle)
            # So that a stopped batch does not even look.
            stopped = _asked_to_stop(should_stop)
            if stopped:
                break

            sending = ""  # set just before an input is handed to the driver
            self._aim = self._clicked_in = None
            try:
                if keys is None:
                    keys = self._keys = (await self._call(self._driver.owner_input)).keys

                # What the step is aimed at.
                front = None
                self._on_its_look(step, changes)
                pictures = any(each.sent or each.how for each in outcomes)  # new ones will come
                marked = self._decided(step, pictures)
                # What the daemon goes on with by itself is on a look of its own.
                on_theirs = before or not self._given.displays or self._given is self.seen()
                if marked is not None and step.mark is None and not on_theirs:
                    if not self._as_given():
                        raise _Refused("picture_changed", _NEWER)
                looked_up = self._looked_up(step)
                if step.action == "type" or marked or looked_up:
                    front = await self._call(self._driver.front)
                    if target is None:
                        target = (front.pid, front.window)
                    elif target != (front.pid, front.window):
                        stopped = "target_changed"
                        break
                if marked is not None and target != (marked.pid, marked.window):
                    # Bringing a window forward is already an act.
                    stopped = await self._interrupted(keys, should_stop)
                    if stopped:
                        break
                    if not await self._call(self._driver.raise_window, marked):
                        name = _shown(marked.name)
                        note = (
                            f"the window '{name}' is in would not come to the front; "
                            "it may have moved"
                        )
                        outcomes.append(StepOutcome(step, False, "", note))
                        stopped = "not_sent"
                        break
                    target = (marked.pid, marked.window)
                if step.action == "type":
                    how, note = "keyboard", ""
                    act = partial(self._type, step, target, keys, should_stop)
                elif marked is not None:
                    how, act, note = await self._on_control(step, marked)
                    if self._is_off(step, marked):
                        note = f"{_CLICKS[step.action][2]} '{_shown(marked.name)}' "
                        note += f"(moved from {_where(step)})"
                else:
                    how, act, note = await self._prepare(step, front, looked_up)

                # The last look: all of the above took time.
                if act is not None and step.action in _NEEDS_SAME_FRONT:
                    front = await self._call(self._driver.front)
                    if target is None:
                        target = (front.pid, front.window)
                    elif target != (front.pid, front.window):
                        stopped = "target_changed"
                        break
                    if step.action == "type" and not front.window:
                        act, note = None, "no window in front"
                if act is None:
                    outcomes.append(StepOutcome(step, False, "", note))
                    stopped = "not_sent"
                    break
                stopped = await self._interrupted(keys, should_stop)
                if stopped:
                    break
                self._on_its_look(step, changes)

                # Nothing may be awaited between that answer and this send.
                sending = how
                try:
                    answer = await act()
                except UnknownApp:
                    if step.action != "open":
                        raise
                    missing = f"nothing called '{_shown(step.text or '')}' was found to open"
                    outcomes.append(StepOutcome(step, False, "", missing))
                    stopped = "not_sent"
                    break
                if step.action == "type":
                    outcome, stopped = answer
                    outcomes.append(outcome)
                    if stopped:
                        break
                    continue
                if answer is False:  # only `press` and `click_control` answer
                    name = _shown(marked.name if marked else step.name or "")
                    if how == "accessibility":
                        note = f"'{name}' changed before it could be pressed"
                    else:
                        note = f"'{name}' changed or was covered before it could be clicked"
                    outcomes.append(StepOutcome(step, False, "", note))
                    stopped = "target_changed"
                    break
                outcomes.append(StepOutcome(step, True, how, note, self._aim))
                # A click at a point brings its window forward, like a press of what is there.
                target = self._clicked_in or target
                if step.action in ("open", "wait"):  # may well change what is in front
                    # After an `open` another window in front is no surprise.
                    self._was_front = target or self._was_front if step.action == "wait" else None
                    target = None
            except (StaleMark, UnknownMark):
                note = f"number {step.mark} is not on the newest pictures"
                outcomes.append(StepOutcome(step, False, "", note))
                stopped = "stale_picture"
                break
            except _Refused as refused:
                stopped, note = refused.args
                outcomes.append(StepOutcome(step, False, "", note))
                break
            except asyncio.CancelledError:
                if sending:
                    note = f"{step.action} was cancelled{_MAYBE}"
                    outcomes.append(StepOutcome(step, False, sending, note))
                raise
            except Exception as error:
                stopped, note = _went_wrong(step, error)
                if isinstance(error, _NeverStarted):
                    sending = ""
                if sending:
                    note += _MAYBE
                outcomes.append(StepOutcome(step, False, sending, note))
                break

        self._was_front = target or self._was_front
        return Report(tuple(outcomes), stopped, len(before) + len(steps) - len(outcomes))

    async def _prepare(
        self, step: Step, front: Front | None, looked_up: bool
    ) -> tuple[str, Callable[[], Any] | None, str]:
        """(how, the one call that sends this step, what to say), for every action but
        `type` and a click on a control the look has settled. With no call, the step is not
        to be sent and the text says why.
        `front` is given for a click whose name is to be `looked_up`. The name of another is on
        nothing near its point, which is then only a point."""
        driver = self._driver

        def send(method: Callable[..., Any], *args: Any, **kwargs: Any) -> Callable[[], Any]:
            return partial(self._call, method, *args, **kwargs)

        if step.action == "wait":
            return "wait", partial(asyncio.sleep, self._wait_seconds), "waited"
        if step.action == "open":
            name = step.text or ""
            act_on = send(driver.open, name, budget=self._budget(step))
            return "open", act_on, f"opened '{_shown(name)}'"
        if step.action == "press":
            chord = parse_chord(step.text or "")
            return "keyboard", send(driver.chord, chord), f"pressed the keys {step.text}"
        if step.action == "scroll":
            dy = step.dy or 0
            direction = "down" if dy >= 0 else "up"
            done = f"scrolled {direction} by {abs(dy)}"
            if step.x is None:
                return "pointer", send(driver.scroll, dy), done
            point, where = await self._point(step)
            if point is None:
                return "", None, where

            def scroll_there() -> None:
                driver.move(*point)  # the wheel turns what is under the pointer
                driver.scroll(dy)

            return "pointer", send(scroll_there), f"{done} at {where}"
        if step.action == "move":
            point, where = await self._point(step)
            if point is None:
                return "", None, where
            return "pointer", send(driver.move, *point), f"moved the pointer to {where}"

        why_not = ""
        if looked_up:
            assert front is not None and step.name is not None
            if not front.window:
                return "", None, "no window in front"
            found = self._by_its_name(step, await self._call(driver.controls, front))
            if isinstance(found, Control):
                return await self._on_control(step, found)
            why_not = found
        if step.x is None:
            return "", None, why_not
        point, where = await self._point(step)
        if point is None:
            return "", None, where
        self._needs_no_yes(step, _judged_at(step, self.seen()))
        landed = _lands_on(point, self.seen())
        self._aimed(step, point, landed)
        self._clicked_in = _window_at(point, landed, self.seen())
        count, button, done = _CLICKS[step.action]
        act_on = send(driver.click, *point, count=count, button=button)
        moving = await self._keeps_changing(step, point)
        still = " (that part of the screen keeps changing)" if moving else ""
        missed = _MISSED if _on_nothing(point, self.seen()) else ""
        if missed and step.name is not None and not looked_up:
            missed += _elsewhere(step, point, self.seen())
        on = ""
        if landed is not None and step.name is not None and landed.role not in _HOLDERS:
            if not _fits(step.name, landed.name):  # the name is not what was pressed
                on = f" on '{_shown(landed.name)}'"
        return "pointer", act_on, f"{done} at {where}{on}{still}{missed}"

    def _by_its_name(self, step: Step, controls: Sequence[Control]) -> Control | str:
        """The one control in front that a click's name is of, or why there is no telling."""
        assert step.name is not None
        matches = _matching(controls, step.name)
        if (
            len(matches) < 2
            and step.x is None
            and getattr(self._driver, "controls_truncated", False)
        ):
            # Another by that name, or the only one, may be among the unread.
            more = "the app has more controls than could be read"
            if getattr(self._driver, "controls_unread", False):
                more = "part of the app's controls could not be read"
            return f"{more}; give a point as well"
        if len(matches) == 1:
            return matches[0]
        if matches:
            return f"{len(matches)} match '{_shown(step.name)}', so which one is meant is not clear"
        return f"no control is named '{_shown(step.name)}'. {_found(controls)}"

    def _as_given(self) -> bool:
        """Whether the newest look lists what the pictures the model has did, each control where
        it was: a named point then means the same on both. One control in the same place is not
        enough: in a list that moved up it is the next one."""

        def listed(seen: Seen) -> tuple[Any, ...]:
            return seen.displays, [replace(each, ref=0) for each in seen.controls]

        return listed(self._given) == listed(self.seen())

    def _on_its_look(self, step: Step, changes: int) -> None:
        """`_Refused` for a click on a point when there has been a look since: one that began
        as the owner spoke can end in the middle of a call. (A number is then an old one.)"""
        a_point = step.action in _CLICKS and step.mark is None and step.x is not None
        if a_point and self.changes != changes:
            raise _Refused("picture_changed", _NEWER)

    def _needs_no_yes(self, step: Step, name: str | None) -> None:
        """What was judged before the batch may be something else by the time it is sent."""
        if not self._asked and asks_first(step, name):
            what = f"'{_shown(name or step.name or '')}'"
            raise _Refused(
                "picture_changed", f"this would press {what}, and the owner has not been asked"
            )

    async def _keeps_changing(self, step: Step, point: tuple[int, int]) -> bool:
        """Compares what is around a bare point now with what the model was given. Another is
        `_Refused`, but only so often in a row; then it is True, and the click goes. A screen
        that cannot be compared is taken to be the same."""
        seen, number = self._given, step.display or 1
        if number > len(seen.pictures):
            return False
        shown, display = seen.pictures[number - 1], seen.displays[number - 1]

        def compared() -> tuple[bytes, float]:
            now = one_picture(self._driver, number, long_edge(shown))
            return now, difference(shown, now, display, patch(point))

        try:
            now, share = await self._call(compared)
        except TimeoutError:
            raise
        except Exception:
            log.warning("desktop: could not compare the screen at a point", exc_info=True)
            return False
        if self._aim is not None:
            self._aim = replace(self._aim, before=now)
        if share <= PATCH_SHARE:
            self._changed = 0
            return False
        if self._changed < _MOST_CHANGED:
            self._changed += 1
            raise _Refused(
                "picture_changed",
                f"the screen at {_where(step)} is not what the pictures showed any more",
            )
        self._changed = 0
        return True

    async def _on_control(
        self, step: Step, control: Control
    ) -> tuple[str, Callable[[], Any] | None, str]:
        """As `_prepare`, for a click on a control that has been found."""
        driver = self._driver
        name = _shown(_taken(control, self.seen()))
        self._needs_no_yes(step, _taken(control, self.seen()))
        self._aimed(step, control.centre, control)
        if step.action == "click" and control.pressable:
            return "accessibility", partial(self._call, driver.press, control), f"pressed '{name}'"
        # Not a plain click, or not pressable: the pointer, on whichever display the
        # control is.
        if not await self._call(driver.on_a_display, *control.centre):
            return "", None, "that control is not on any display"
        count, button, done = _CLICKS[step.action]
        act_on = partial(self._call, driver.click_control, control, count=count, button=button)
        return "pointer", act_on, f"{done} '{name}'"

    async def _type(
        self,
        step: Step,
        target: tuple[int, int],
        keys: int,
        should_stop: Callable[[], bool],
    ) -> tuple[StepOutcome, str]:
        """Types in segments, looking before each one as before a step: a newline or
        another program can move the keyboard mid-text. Returns the outcome and why it
        stopped ("" when all of it went). The caller has just looked, so the first
        segment goes without another look."""
        text = step.text or ""
        typed = 0
        sending = False
        try:
            for segment in _segments(text):
                if typed:
                    front = await self._call(self._driver.front)
                    note = f"typed {typed} of {len(text)} characters"
                    if target != (front.pid, front.window):
                        stopped = "target_changed"
                    else:
                        stopped = await self._interrupted(keys, should_stop)
                    if stopped:
                        return StepOutcome(step, True, "keyboard", note), stopped
                sending = True
                await self._call(
                    self._driver.type_text,
                    segment,
                    budget=self._budget(replace(step, text=segment)),
                )
                sending = False
                typed += len(segment)
        except Exception as error:
            stopped, note = _went_wrong(step, error)
            if isinstance(error, _NeverStarted):
                sending = False
            if sending:
                note += _MAYBE
            if typed:
                note = f"typed {typed} of {len(text)} characters, then {note}"
            how = "keyboard" if sending or typed else ""
            return StepOutcome(step, typed > 0, how, note), stopped
        return StepOutcome(step, True, "keyboard", f"typed {len(text)} characters"), ""

    async def _interrupted(self, keys: int, should_stop: Callable[[], bool]) -> str:
        """Why nothing more should be sent, or "". `should_stop` is asked last and
        nothing is awaited after it."""
        owner = await self._call(self._driver.owner_input)
        if owner.button_down or owner.keys > keys:
            return "owner_took_over"
        return _asked_to_stop(should_stop)

    def _marked(self, number: int) -> Control:
        if self._marks is None:
            raise UnknownMark(number)
        return self._marks.resolve(number).control

    def _decided(
        self, step: Step, waited: bool = False, strict: bool = False
    ) -> Control | None:
        """The control a click is on by the newest look alone, for a step that was `read`: that
        of its number, or the one that its point and its name both mean. None when the look does
        not settle it: a bare point, a bare name, or a name that nothing near the point has.
        Raises `_Refused` when a number is not what it was called, or when the point and the
        name do not agree. `waited`: as for `_not_that`."""
        if step.mark is not None:
            control = self._marked(step.mark)
            if why_not := _not_that(step, control, self.seen(), waited, strict):
                raise _Refused("misaimed", why_not)
            return control
        return _meant(step, self.seen()) if _is_named_point(step) else None

    def _looked_up(self, step: Step) -> bool:
        """Whether a click's name is looked up in the window in front when it is sent."""
        return _by_name(step) and not (_is_named_point(step) and self.seen().displays)

    def _is_off(self, step: Step, control: Control) -> bool:
        """Whether a named point is beside the control it means."""
        point = _point_of(step, self.seen()) if _is_named_point(step) else None
        return point is not None and not _shows_at(control, point)

    async def _point(self, step: Step) -> tuple[tuple[int, int] | None, str]:
        """The model's 0-1000 grid to points on the display it named, and how to say
        where that is; without a point, why there is none."""
        assert step.x is not None and step.y is not None
        displays = await self._call(self._driver.displays)
        number = step.display or 1
        if number > len(displays):
            return None, f"display {number} is not connected; the last one is {len(displays)}"
        return _on_display(step.x, step.y, displays[number - 1]), _where(step)

    def _budget(self, step: Step) -> float:
        """The deadline for the call that sends `step`: typing takes as long as the
        text is long, and opening as long as a launch."""
        if step.action == "open":
            return _OPEN_SECONDS
        if step.action == "type":
            return self._call_timeout + len(step.text or "") / 100
        return self._call_timeout

    def _hung(self) -> bool:
        return self._abandoned is not None and not self._abandoned.done()

    async def _call(
        self,
        method: Callable[..., Any],
        *args: Any,
        budget: float | None = None,
        **kwargs: Any,
    ) -> Any:
        """Every driver call: off the event loop, under a deadline (`call_timeout`
        unless `budget` says otherwise). A call that misses it, or whose `run` is
        cancelled, is withdrawn if it has not started. One already running cannot be
        stopped: nothing else is submitted until it returns. (The interpreter still
        joins its thread at exit.)"""
        if self._hung():
            raise TimeoutError
        # Submitted here and now, unlike a task, which starts a loop turn later.
        job = self._worker.submit(method, *args, **kwargs)
        waiting = asyncio.wrap_future(job)
        # Read its eventual error, so asyncio does not report it as lost.
        waiting.add_done_callback(lambda done: done.cancelled() or done.exception())
        try:
            await asyncio.wait(
                {waiting}, timeout=self._call_timeout if budget is None else budget
            )
        finally:
            # Out of time, or `run` itself was cancelled. `job` is cancelled, not
            # `waiting`: it alone knows whether the call has started.
            if not job.done() and not job.cancel():
                self._abandoned = job
        if job.cancelled():
            raise _NeverStarted
        if not job.done():
            raise TimeoutError
        return job.result()


def _by_name(step: Step) -> bool:
    return step.action in _CLICKS and step.name is not None and step.mark is None


def _is_named_point(step: Step) -> bool:
    return _by_name(step) and step.x is not None


def _where(step: Step) -> str:
    on = "" if step.display is None else f" on display {step.display}"
    return f"({step.x}, {step.y}){on}"


def _asked_to_stop(should_stop: Callable[[], bool]) -> str:
    try:
        return "owner_spoke" if should_stop() else ""
    except Exception:
        log.warning("desktop: should_stop failed", exc_info=True)
        return "failed"


def _went_wrong(step: Step, error: Exception) -> tuple[str, str]:
    """(stopped, note) for a driver call that did not come back properly."""
    if isinstance(error, TimeoutError):
        return "not_answering", "the Mac did not answer in time"
    log.warning("desktop: the driver failed on %s", step.action, exc_info=error)
    return "failed", f"the desktop driver failed: {_shown(str(error))}"


def _segments(text: str) -> list[str]:
    """Pieces of at most `_SEGMENT_CHARS`, cut only just after a space or a newline,
    so never inside a word or a grapheme cluster. A longer unbroken run stays whole."""
    segments = [""]
    for word in re.findall(r"[^ \n]*[ \n]|[^ \n]+", text):
        if segments[-1] and len(segments[-1]) + len(word) > _SEGMENT_CHARS:
            segments.append("")
        segments[-1] += word
    return segments


def _plain(name: str) -> str:
    return unicodedata.normalize("NFC", name.casefold()).strip()


def _matching(controls: Sequence[Control], name: str) -> list[Control]:
    wanted = _plain(name)
    return [control for control in controls if _plain(control.name) == wanted]


def _on_display(x: int, y: int, display: Display) -> tuple[int, int]:
    """The model's 0-1000 grid to points."""
    return (
        display.x + min(round(x * display.w / GRID), display.w - 1),
        display.y + min(round(y * display.h / GRID), display.h - 1),
    )


def _within(point: tuple[int, int], frame: Sequence[float]) -> bool:
    x, y, w, h = frame
    return 0 <= point[0] - x < w and 0 <= point[1] - y < h


def _around(one: Frame, other: Frame) -> Frame:
    """The smallest that holds both."""
    left, top = min(one[0], other[0]), min(one[1], other[1])
    right = max(one[0] + one[2], other[0] + other[2])
    bottom = max(one[1] + one[3], other[1] + other[3])
    return left, top, right - left, bottom - top


def _point_of(step: Step, seen: Seen) -> tuple[int, int] | None:
    number = step.display or 1
    if step.x is None or step.y is None or number > len(seen.displays):
        return None
    return _on_display(step.x, step.y, seen.displays[number - 1])


def _shows_at(control: Control, point: tuple[int, int]) -> bool:
    """Whether it is there and, as far as is known, nothing covers it there."""
    return _within(point, (control.x, control.y, control.w, control.h)) and (
        not control.shown or any(_within(point, part) for part in control.shown)
    )


def _away(control: Control, point: tuple[int, int]) -> float:
    """From the point to the nearest of the control, 0 when it is on it."""
    x, y = point
    return math.hypot(
        max(control.x - x, 0, x - control.x - control.w),
        max(control.y - y, 0, y - control.y - control.h),
    )


def _label(name: str) -> str:
    return " ".join(_plain(name).split())


def _fits(one: str, other: str) -> bool:
    """Whether two labels are one, or one is part of the other."""
    shorter, longer = sorted((_label(one), _label(other)), key=len)
    return shorter == longer or (len(shorter) >= 2 and shorter in longer)


def _meant(step: Step, seen: Seen) -> Control | None:
    """As `BatchRunner._decided`, for a point with a name. Only a control with that very label
    is pressed for it: "저장" is part of "저장 안 함", and "OK" of "Book"."""
    point = _point_of(step, seen)
    if point is None:
        return None
    wanted = step.name or ""
    under = _under(point, seen)
    if any(each in under for each in _numbered(step.within, seen)):
        return None  # the point as it is
    windows = {
        (control.pid, control.window)
        for control in seen.controls
        if any(_within(point, part) for part in control.shown)
    }
    near = [
        control
        for control in seen.controls
        if _label(control.name) == _label(wanted)
        and _away(control, point) <= _NEAR
        # The window the point is on; where that is not known, any.
        and (not control.shown or (control.pid, control.window) in windows)
        # Beside the point only where no other of that label can have gone unlisted.
        and (control in under or (control.pid, control.window) not in seen.unread)
    ]
    on = [control for control in near if control in under]
    if on and (found := _the_one(on)) is not None:
        return found
    carriers = [each for each in under if each not in near and _fits(wanted, each.name)]
    if near:
        # The point may be on another whose label has the name in it, with the one meant inside.
        found = _the_nearest(near, point)
        rivals = [each for each in carriers if found is None or not _shows_at(each, found.centre)]
        if found is not None and not rivals:
            return found
        raise _Refused(
            "misaimed",
            f"near {_where(step)} {_several(wanted, _apart(near), rivals, seen)}",
        )
    # Only a name that is somewhere else says the point is on the wrong control, as the label
    # of another or in that of what is around the point: a label is often not the words that
    # show (7 of 15 calls were refused in real use).
    named = carriers or any(_label(each.name) == _label(wanted) for each in seen.controls)
    there = next((each for each in under if each.role not in _HOLDERS), None)
    if named and there is not None and not any(_area(each) <= _area(there) for each in carriers):
        raise _Refused(
            "misaimed",
            f"at {_where(step)} the pictures show '{_shown(there.name)}' ({there.role}), not "
            f"'{_shown(wanted)}'. Choose again from the pictures",
        )
    return None


def _several(
    wanted: str, groups: Sequence[Sequence[Control]], rivals: Sequence[Control], seen: Seen
) -> str:
    """What to say when more than one control fits a name: each with where it is."""
    alike = [each for group in groups if (each := _the_one(group)) is not None]
    alike.sort(key=lambda each: (each.y, each.x))
    places: dict[str, list[str]] = {}
    for each in [*alike, *rivals][:_NAMES_LISTED]:
        where = _place(each, seen) or "the edge of a display"
        places.setdefault(f"'{_shown(each.name)}'", []).append(where)
    all_of_them = ", ".join(f"{name} at {' and at '.join(each)}" for name, each in places.items())
    return (
        f"more than one control fits '{_shown(wanted)}': {all_of_them}. "
        "Send the point of the one you mean, with its name"
    )


def _named_instead(step: Step, control: Control, seen: Seen) -> list[list[Control]]:
    """The other listed controls that have exactly the name a number came with, each with
    those it lies in: those on the number's display, or with none there, wherever they are."""
    wanted = _label(step.name or "")
    named = [each for each in seen.controls if each != control and _label(each.name) == wanted]
    its = _display_of(step, seen)
    frames = [(each.x, each.y, each.w, each.h) for each in seen.displays if each.index == its]
    here = [each for each in named if any(_within(each.centre, frame) for frame in frames)]
    return _apart(here or named)


def _by_its_name(step: Step, control: Control, seen: Seen) -> Step:
    """A number that came with a name that is not the label of `control`, and no point: the one
    other control that has the name, by its number or, without one, by its middle. As it came
    when there is none, which `_not_that` lets through, or more than one, which it refuses."""
    groups = _named_instead(step, control, seen)
    found = _the_one(groups[0]) if len(groups) == 1 else None
    if found is None:
        return step
    number = next((mark.number for mark in seen.numbered if mark.control == found), None)
    if number is not None:
        return replace(step, mark=number)
    x, y = found.centre
    for display in seen.displays:
        if _within((x, y), (display.x, display.y, display.w, display.h)):
            across = round((x - display.x) * GRID / display.w)
            down = round((y - display.y) * GRID / display.h)
            return replace(step, mark=None, x=across, y=down, display=display.index)
    return step


def _numbered(number: int | None, seen: Seen) -> list[Control]:
    """The control that has the number on that look, if any."""
    return [mark.control for mark in seen.numbered if mark.number == number]


def _display_of(step: Step, seen: Seen) -> int | None:
    """The display that the step's number is on."""
    return next((mark.display for mark in seen.numbered if mark.number == step.mark), None)


def _same(one: str, other: str) -> bool:
    """Whether two labels are one, whatever the case, the white space and the signs: "새로 고침"
    and "새로고침", "저장…" and "저장...". Never when one is only part of the other."""
    one, other = _label(one), _label(other)
    letters, others = ("".join(filter(str.isalnum, each)) for each in (one, other))
    return one == other or (bool(letters) and letters == others)


def _is_called(control: Control, name: str, seen: Seen) -> bool:
    """Whether `name` is the label of the control with the number. A sign apart it is not,
    when another listed control has exactly that name: "A+" beside an "A-", "1" beside "-1"."""
    if _label(name) in (_label(control.name), _label(_shown(control.name))):  # as it was told
        return True
    return _same(control.name, name) and not any(
        _label(each.name) == _label(name) for each in seen.controls
    )


def _picks_another(step: Step, control: Control, seen: Seen) -> bool:
    """Whether the point of `step` is on another control of `control`'s name, or clearly nearer
    to one, as `_the_nearest` has it."""
    point = _point_of(step, seen)
    if point is None:
        return False
    alike = [
        each
        for each in seen.controls
        if _same(each.name, control.name) and (each == control or _away(each, point) <= _NEAR)
    ]
    found = _the_nearest(alike, point) if control in alike else None
    return found is not None and _the_one([found, control]) is None


def _on_its_display(step: Step, seen: Seen) -> Step:
    """A named point that came without a display, on the one display where a control of that
    name is near it. On the first, as before, when no display or more than one has such."""
    near = _where_named(step, seen)
    return replace(step, display=near[0]) if len(near) == 1 and near != [1] else step


def _by_its_number(point: Step, step: Step, control: Control, seen: Seen) -> Step:
    """`point`, which `step` became because its number is of `control` and its name is not that
    label - or what the number and the point say, when the name says nothing: no control on that
    display has it, or has it in its label (a label in another language). Inside the control the
    point is clicked as it is, and never the control: what is listed may hold what is not, as a
    card does a button. On nothing, at most `_BESIDE` from the control and nearer to it than to
    any other, the control is meant, and the step is its number with its label."""
    where = _point_of(point, seen)
    if where is None or point.name is None:
        return point
    display = seen.displays[(point.display or 1) - 1]
    frame = (display.x, display.y, display.w, display.h)
    listed = [each for each in seen.controls if each.name.strip()]
    if any(_fits(point.name, each.name) for each in listed if _within(each.centre, frame)):
        return point
    if _shows_at(control, where):
        return replace(point, within=step.mark)
    away = _away(control, where)
    if away > _BESIDE or any(_away(each, where) <= away for each in listed if each != control):
        return point
    # A name that asks first is not dropped for a label that does not.
    if _asks(point.name) and not _asks(control.name):
        return point
    return replace(step, name=control.name)


def _where_named(step: Step, seen: Seen) -> list[int]:
    """The displays where a control of the step's name is near its point, for a named point
    that came without a display."""
    if not _is_named_point(step) or step.display is not None or step.name is None:
        return []
    assert step.x is not None and step.y is not None
    return [
        display.index
        for display in seen.displays
        if any(
            _same(each.name, step.name)
            and _within(each.centre, (display.x, display.y, display.w, display.h))
            and _away(each, _on_display(step.x, step.y, display)) <= _NEAR
            for each in seen.controls
        )
    ]


def _not_that(
    step: Step, control: Control, seen: Seen, waited: bool = False, strict: bool = False
) -> str:
    """Why `control`, which has the step's number, is not pressed for it, or "". For a target
    without a number the model makes one up, and the name beside it is right: so the number
    counts only when the label is that name or no listed control has the name (a label is often
    not the words that show), and a number alone says nothing. `waited`: by the time it is told,
    there are new pictures and numbers. `strict`: only the label counts, for a yes."""
    number = step.mark
    if step.name is None:
        if waited:
            return (
                f"number {number} came without the name of its control. A number always goes "
                "with its name"
            )
        return (
            f"say what number {number} is — send its name with it. If the control you mean has "
            "no number, send its name with x and y"
        )
    if _is_called(control, step.name, seen):
        return ""
    others = [] if strict else _named_instead(step, control, seen)
    if not others and not strict:
        return ""  # the name is of nothing else: the number says what is meant
    if len(others) > 1:
        return _several(step.name, others, (), seen)
    its = f"number {number} is '{_shown(control.name)}' ({control.role}), not '{_shown(step.name)}'"
    if waited:
        return its
    return (
        f"{its}. If you mean that control, send number {number} with the name "
        f"'{_shown(control.name)}'. If you mean another, send its name with x and y, and no number"
    )


def _under(point: tuple[int, int], seen: Seen) -> list[Control]:
    """What that look shows at the point and has a name for, the smallest first."""
    there = [each for each in seen.controls if each.name.strip() and _shows_at(each, point)]
    return sorted(there, key=_area)


def _taken(control: Control, seen: Seen) -> str:
    """The name a click on a settled control is judged and told by: its own, or, for a text or
    a picture that the pointer goes to the middle of, that of what takes the click there when
    that asks first."""
    if control.pressable or control.role not in ("text", "image"):
        return control.name
    takes = (
        each.name
        for each in _under(control.centre, seen)
        if each.pressable or each.role not in ("text", "image")
    )
    name = next(takes, control.name)
    return name if _asks(name) else control.name


def _lands_on(point: tuple[int, int], seen: Seen) -> Control | None:
    """The listed control that takes a click at the point: the smallest there, labels and
    pictures aside."""
    return next((each for each in _under(point, seen) if each.role not in ("text", "image")), None)


def _window_at(
    point: tuple[int, int], landed: Control | None, seen: Seen
) -> tuple[int, int] | None:
    """The (pid, window) a click at the point is in: that of the control it lands on, or the
    one window that look knows to show there. None when it knows of none, or of more."""
    if landed is not None and landed.window:
        return landed.pid, landed.window
    there = {
        (each.pid, each.window)
        for each in seen.controls
        if each.window and any(_within(point, part) for part in each.shown)
    }
    return there.pop() if len(there) == 1 else None


def _judged_at(step: Step, seen: Seen) -> str | None:
    """The name `asks_first` is to judge a click by that goes to its point as it is: of what it
    would press there, and of what is there and carries the name it came with, one that asks if
    any does; else what carries the name or, for a name that nothing there carries, what it
    would press."""
    point = _point_of(step, seen)
    if point is None:
        return None
    under = _under(point, seen)
    pressed = [each.name for each in under if each.pressable][:1]
    # One that offers no press takes the click all the same, and so does what a picture is in.
    pressed += [each.name for each in under if each.role not in ("text", "image")][:1]
    names = [each.name for each in under if step.name is not None and _fits(step.name, each.name)]
    inside = [each.name for each in _numbered(step.within, seen) if each in under]
    # A name that nothing there carries is not what is pressed: the owner is asked by what is.
    other = pressed[:1] if step.name is not None and step.within is None else []
    return next(filter(_asks, [*pressed, *names, *inside]), (names or other or [None])[0])


def _elsewhere(step: Step, point: tuple[int, int], seen: Seen) -> str:
    """Where the one control is that has the name of a point on nothing. Not of one near it, that
    was not pressed for a reason: the one meant may be another, which was not listed."""
    named = [each for each in seen.controls if _label(each.name) == _label(step.name or "")]
    if len(named) != 1 or _away(named[0], point) <= _NEAR:
        return ""
    where = next(
        (f"number {mark.number}" for mark in seen.numbered if mark.control == named[0]),
        _place(named[0], seen),
    )
    return f"; '{_shown(named[0].name)}' is at {where}" if where else ""


def _place(control: Control, seen: Seen) -> str:
    """Its middle, as the model gives a point, or "" when that is on no display."""
    x, y = control.centre
    for display in seen.displays:
        if _within((x, y), (display.x, display.y, display.w, display.h)):
            across = round((x - display.x) * GRID / display.w)
            down = round((y - display.y) * GRID / display.h)
            return f"({across}, {down}) on display {display.index}"
    return ""


def _asks(name: str) -> bool:
    return asks_first(Step("click", "none"), name)


def _the_one(controls: Sequence[Control]) -> Control | None:
    """The one there is, or, of several that lie in one another, such as a link and its text,
    the smallest that can be pressed. None when they are apart."""
    if not controls:
        return None
    centre = min(controls, key=_area).centre
    if not all(_within(centre, (each.x, each.y, each.w, each.h)) for each in controls):
        return None
    return min(controls, key=lambda each: (not each.pressable, _area(each)))


def _apart(controls: Sequence[Control]) -> list[list[Control]]:
    """The same, each with those it lies in or that lie in it."""
    groups: list[list[Control]] = []
    for control in sorted(controls, key=_area):
        mine = next((each for each in groups if _the_one([*each, control]) is not None), None)
        if mine is None:
            groups.append([control])
        else:
            mine.append(control)
    return groups


def _the_nearest(controls: Sequence[Control], point: tuple[int, int]) -> Control | None:
    """The one there is, or the one at most half as far from the point as every other."""
    groups = _apart(controls)
    away = [min(_away(each, point) for each in group) for group in groups]
    nearest = min(range(len(groups)), key=away.__getitem__)
    others = [far for index, far in enumerate(away) if index != nearest]
    if any(far == 0 or far < 2 * away[nearest] for far in others):
        return None
    return _the_one(groups[nearest])


def _area(control: Control) -> int:
    return control.w * control.h


def _on_nothing(point: tuple[int, int], seen: Seen) -> bool:
    """Whether that look surely found no control at the point: a window is known to show
    there, it was listed to the end, and none of what was listed is there. A window that was
    not, and of which nothing is known, may be the one that is there."""
    there, known = set(), set()
    for control in seen.controls:
        if _within(point, (control.x, control.y, control.w, control.h)):
            return False
        window = (control.pid, control.window)
        known.add(window)
        if any(_within(point, part) for part in control.shown):
            there.add(window)
    return bool(there) and not there & seen.unread and seen.unread <= known


def _aimed_at(step: Step, seen: Seen) -> Control | None:
    """The one control on that look a step's number, its named point or, in whatever window,
    its name is of."""
    if step.mark is None and _is_named_point(step) and seen.displays:
        try:
            return _meant(step, seen)
        except _Refused:
            return None
    if step.mark is not None:
        found = [mark.control for mark in seen.numbered if mark.number == step.mark]
    else:
        found = _matching(seen.controls, step.name) if step.name is not None else []
    return found[0] if len(found) == 1 else None


def _shown(text: str) -> str:
    """Screen text on one short line, so it cannot pose as a line of the report."""
    return " ".join(text.split())[:_NAME_CHARS]


def _found(controls: Sequence[Control]) -> str:
    names = list(dict.fromkeys(_shown(control.name) for control in controls))
    names = [name for name in names if name][:_NAMES_LISTED]
    return f"Found: {', '.join(names)}" if names else "No named controls were found"
