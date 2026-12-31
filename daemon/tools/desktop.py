"""The `desktop` tool: drives the owner's Mac by voice, one batch of steps per look.

What a step is and how it is sent is `daemon/desktop/`; this is what the model gets back,
and the batch that waits for the owner's yes
(docs/superpowers/specs/2026-12-29-desktop-control-design.md §2, §3 and §5).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Protocol

from daemon.desktop.confirm import Confirmations, Held
from daemon.desktop.driver import Display
from daemon.desktop.look import NOTHING_NEW, Look, Looker, shows_nothing_new
from daemon.desktop.marks import Seen
from daemon.desktop.plan import (
    PlanError,
    Step,
    asks_first,
    cut_for_fresh_look,
    describe,
    desktop_parameters,
    parse_batch,
)
from daemon.desktop.runner import BatchRunner, Report, StepOutcome
from daemon.llm.base import ImageBlock, ToolSpec
from daemon.tools.base import Risk, ToolError, ToolOutput
from daemon.tools.command_gate import ASK_AGAIN
from daemon.tools.schema import DESKTOP_TOOL_NAME

log = logging.getLogger(__name__)

_ASK_FIRST = (
    "Not sent. This would {what}. Ask the owner, in one short sentence, whether to go "
    "ahead, and then wait. If they clearly say yes, call desktop again with the same steps "
    "and confirmed set to true. If they say no, or anything unclear, do not call: tell them "
    "nothing was done."
)
_NOW = "These are the owner's screens now. "
_AFTER_BATCH = (
    "These are the owner's screens now. If what the owner asked for is not done yet, send the "
    "next step from these pictures; if it is done, say what happened and do nothing more."
)
# The owner may have said to stop, so nothing here speaks of a next step.
_AFTER_STOP = (
    "These are the owner's screens now. Say what happened, and do nothing more unless the "
    "owner asked for more."
)
# In 4 of 4 runs the daemon said that it had stopped, and not what it had done by then.
_AFTER_SPEECH = (
    "These are the owner's screens now. The owner spoke, but what is marked Sent had already "
    "gone out: tell them which steps those were, and do nothing more unless the owner asked "
    "for more."
)
_NOT_FINISHED = (
    "The owner's request is not finished: {steps} waited for these pictures, so send {them} "
    "now, with what the pictures show."
)
# Beside "1 more step waits: decide again" and "if it is done, do nothing more" the second press
# followed 5 times in 20, after "is not finished: send it now" 16 in 19. So one order, and never
# "do nothing more" while a step waits that nothing has stopped.
_NOT_SURE = (
    "The owner's request is not finished: {steps} waited for these pictures. The last click shows "
    "no change: if the pictures show that it worked, send {them} now; if not, choose again from "
    "them."
)
_CHOOSE_AGAIN = "Choose again from these pictures."
_NO_LOOK = "Not sent: there was no picture of the screens yet for that point to be on."
# Not one pixel of its display: the press may well have shown on another.
_OR_CHOOSE_AGAIN = (
    "These are the owner's screens now. If they show that what the owner asked for is done, say "
    "what happened and do nothing more; if not, choose again from them."
)
_STILL_CHANGING = "The screen was still changing when these pictures were taken."
# How the endings above read where the look brought no picture: the screens are as the model
# has them (`look.NOTHING_NEW` says so before them), and "these" would point at nothing.
_WITHOUT_PICTURES = (
    ("waited for these pictures", "waited for this look"),
    ("these pictures", "the last pictures"),
    ("the pictures show", "the last pictures show"),
)
_NO_PICTURE = "No picture of the screens could be taken, so you cannot see what they show now."
_FRONT_CHANGED = "Not done: the window in front changed while waiting. Nothing was sent."
_FRONT_UNREAD = "Not sent: the Mac did not say which window is in front. Tell the owner."
_FRONT_MOVED = "Not sent: the window in front changed since the pictures you chose from."
_BUSY ="Not sent: another batch is still running. Wait for its result."
_REPEATED = (
    "Not sent: this is the batch that was just sent, with the same steps. If the newest "
    "pictures show it is needed once more, call again."
)


# Seconds at most that a look waits for the screen to come to rest, by what was sent last.
_REST_CEILING = {"click": 1.2, "double_click": 1.2, "right_click": 1.2, "open": 2.0}
_KEYS_CEILING = 1.0
# A batch of nothing else may be sent twice in a row, when the screen has changed.
_CLICKS_ONLY = frozenset({"click", "double_click", "right_click", "wait"})
# A click that these stopped is still to be made, and "do nothing more" would end the request.
_CHOOSES_AGAIN = frozenset({"misaimed", "picture_changed", "repeated"})
_SAME_SPOT = 10  # of the 1000 across or down a picture


class DesktopControl(Protocol):
    """What the voice conversation is handed."""

    def owner_spoke(self) -> None:
        """Stops the running batch before its next step, or the one about to start: speech
        that is under way when a call arrives counts too."""
        ...

    def new_request(self) -> None:
        """The owner has begun a new utterance, or words that were already being said go on
        (then after `owner_spoke`). Only the former counts for a held batch: the first is
        the owner having spoken since they were asked, and a second ends the hold."""
        ...

    def confirmation_pending(self) -> bool: ...

    async def look_for_speech(self) -> Look | None:
        """What to show the model when the owner starts to speak; None when it has
        already seen it, or when a new look would do harm."""
        ...

    def look_given(self, look: Look) -> None:
        """That one has been sent to the model: it may be held back for a while, or dropped.
        One with no pictures has nothing to send and is given as it is: the screens are as
        the model has them."""
        ...

    def spared(self) -> int:
        """The looks of this session that were given without a picture, because the screens
        were as the model had them."""
        ...

    async def shown_after_open(self, content: str) -> ToolOutput | None:
        """`open_path` has just opened something and said `content`: that with pictures of the
        screens once they rest, which then count as given. None when there are none to give."""
        ...


class DesktopTool:
    """Implements `Tool` and `DesktopControl`."""

    risk: Risk = "guarded"
    # It does bring some, the screens. Not counted, by the owner's choice (docs/adr/0025).
    brings_outside_content = False

    def __init__(
        self,
        runner: BatchRunner,
        *,
        looker: Looker,
        confirmations: Confirmations,
        max_batches: int = 20,
        skip_same_look: bool = False,
    ) -> None:
        self._runner = runner
        self._looker = looker
        self._confirmations = confirmations
        self._max_batches = max_batches
        self._skip_same = skip_same_look
        # The displays and the still of each that the model was last given, as captured. A
        # look is compared with these and never with one that was not sent, so that what is
        # left out again and again cannot drift away from what the model has.
        self._theirs: tuple[tuple[Display, ...], tuple[bytes, ...]] | None = None
        self._spared = 0  # looks given without a picture
        self._running = False
        self._owner_spoke = False
        # Whether `owner_spoke` has been called since the last `new_request`: the next one
        # is then for words that were already being said, and no answer to a held batch.
        self._words_ran_on = False
        # Of this spoken request.
        self._batches = 0
        self._last_sent: tuple[Step, ...] | None = None
        self._sent_on: tuple[Seen, int | None] = Seen(), None  # its look, and its display
        self._held_on = 0  # `runner.changes` of the look the held batch was decided on
        self.spec = ToolSpec(
            name=DESKTOP_TOOL_NAME,
            description=(
                "Work the owner's computer: open apps and folders, click, scroll, type and "
                "press keys, at points on the newest pictures of the screens. The result says "
                "what each step did and brings new pictures."
            ),
            parameters=desktop_parameters(),
        )

    def preview(self, arguments: Mapping[str, Any]) -> str:
        try:
            batch = parse_batch(_plan(arguments), self._runner.same_control)
            return self._what(self._runner.for_typing(batch))
        except PlanError as error:
            return f"desktop, not a valid batch: {error}"

    async def run(self, arguments: Mapping[str, Any]) -> ToolOutput:
        # Before anything can refuse this call: the owner's next "응" would be to what the
        # model says about the refusal. Only a call that says `confirmed` can run what was
        # held, and only this once.
        held = self._confirmations.take()
        confirmed = isinstance(arguments, Mapping) and arguments.get("confirmed") is True
        if not confirmed:
            held = None
        if self._running:
            return ToolOutput(_BUSY)
        self._running = True
        try:
            return await self._run(_plan(arguments), held, confirmed)
        finally:
            # Cleared here and not at the start, where it would forget an owner who was
            # already speaking.
            self._running = self._owner_spoke = False

    async def _run(
        self, arguments: Mapping[str, Any], held: Held | None, confirmed: bool
    ) -> ToolOutput:
        """`held` is what was waiting when the model called with `confirmed`. It is the
        owner's yes only for the same steps, and only if they have begun to speak since
        they were asked: the model cannot answer its own question. Anything else is a new
        request, which is held and asked about like any other."""
        self._batches += 1
        if self._batches > self._max_batches:
            return ToolOutput(
                f"Not sent: that is {self._max_batches} batches for one request. Stop, "
                "tell the owner how far you got, and ask how to go on."
            )
        try:
            batch = parse_batch(arguments, self._runner.same_control)
        except PlanError as error:
            raise ToolError(str(error)) from error
        # Before anything judges the batch: the hold, the checks and the cut are of what is
        # clicked. Nothing is awaited between its reading of the look and theirs.
        batch = await self._runner.aimed_for_typing(batch)
        steps, _ = cut_for_fresh_look(batch)
        decided_on = self._runner.changes  # a look that began earlier may still come

        # Whether a yes is to what was held is never settled by the model's own wording.
        yes = held is not None and held.spoken_since and self._is_what_was_held(held, steps)
        held_front = held.front if held is not None and yes else None
        if held is not None and held_front is not None:
            # Nothing has looked since these were held, and if something did the runner stops
            # at that step.
            front = await self._runner.front()
            if front != held_front:
                return ToolOutput(_FRONT_UNREAD if front is None else _FRONT_CHANGED)
            steps, decided_on = held.steps, self._held_on  # as asked, at the points asked about
        else:
            if await self._runner.front_moved(batch):
                # Before the repeat rule: sent again from the pictures this brings, it goes.
                self._last_sent = None
                self._runner.allow_again()
                look = await self._looker.look(force=True)
                shown = await self._shown(_FRONT_MOVED, look)
                return shown if look is None else _ended(shown, _CHOOSE_AGAIN)
            if batch == self._last_sent:
                self._last_sent = None
                self._runner.allow_again()
                # On a screen that has changed a click is the next one: of the row, say, that has
                # come to where the last one was. A text would only be typed twice.
                clicks = all(step.action in _CLICKS_ONLY for step in batch)
                if not clicks or await self._runner.is_as_it_was(*self._sent_on):
                    return ToolOutput(_REPEATED)
            # A point is on a picture: when this session's model has been given none, nothing
            # is clicked, and what a click would press could not be asked about.
            if not self._runner.has_pictures() and any(_is_pointed(step) for step in batch):
                self._last_sent = None
                look = await self._looker.look(force=True)
                shown = await self._shown(_NO_LOOK, look)
                return shown if look is None else _ended(shown, _CHOOSE_AGAIN)
            asks = any(map(asks_first, steps, self._runner.names_seen(steps)))
            front = await self._runner.front() if asks else None
            # Nothing is awaited between this and the hold. A point on other pictures than the
            # model has is never asked about: the yes would be wasted.
            if asks and (why_not := self._runner.not_on_theirs(steps, decided_on)):
                self._last_sent = None
                look = await self._looker.look(force=True)
                shown = await self._shown(f"Not sent: {why_not}.", look)
                return shown if look is None else _ended(shown, _CHOOSE_AGAIN)
            if asks:
                if front is None:
                    return ToolOutput(_FRONT_UNREAD)
                what = self._what(steps)
                self._confirmations.hold(steps, what, front)
                self._held_on = decided_on
                ask = _ASK_FIRST.format(what=what)
                return ToolOutput(f"{ask} {ASK_AGAIN}" if confirmed else ask)
        try:
            return await self._send(batch, steps, held_front, decided_on)
        except asyncio.CancelledError as error:
            # For the audit row: input that has gone out is not taken back.
            raise asyncio.CancelledError(self._runner.so_far().text()) from error

    async def _send(
        self,
        batch: tuple[Step, ...],
        steps: tuple[Step, ...],
        front: tuple[int, int] | None,
        decided_on: int,
    ) -> ToolOutput:
        """`steps` are the first of `batch`, decided on the look `runner.changes` had come to
        by then, and with a `front` the owner has said yes to them. The rest waits for a fresh
        look, and is sent from here for as long as `BatchRunner.goes_on` lets it: asked to
        choose again on the new pictures, the model said it was done, or pressed the button
        beside it (12 of 16 runs). So it is asked only when the screen is another."""
        seen = self._runner.seen()  # what the model decided the batch on
        done: tuple[StepOutcome, ...] = ()
        asked = front is not None
        rest = batch[len(steps) :]
        while True:
            report = await self._runner.run(
                steps,
                should_stop=lambda: self._owner_spoke,
                front=front,
                before=done,
                changes=decided_on,
                asked=asked,
            )
            # With `how`, a step that was not confirmed may have arrived all the same.
            touched = any(outcome.sent or outcome.how for outcome in report.outcomes)
            self._last_sent = batch if touched else None
            self._sent_on = seen, self._runner.acted_on(report)[1]
            look, rested = None, True
            show = touched or report.stopped == "picture_changed"
            if show:
                look, rested = await self._look_after(report)
                decided_on, asked = self._runner.changes, False
                if look is not None:
                    report = await self._runner.judged(report)
            # Not on top of a click that may have missed: around the next point nothing has
            # changed then either, and what it was to open is not there.
            idle = bool(report.outcomes) and report.outcomes[-1].did_nothing
            if not rest or look is None or report.stopped or self._owner_spoke or idle:
                break
            steps, _ = cut_for_fresh_look(rest)
            # What needs a yes is not asked about from here: the model sends it, and is told
            # to ask.
            front = await self._runner.goes_on(steps)
            if front is None:
                break
            done, rest = report.outcomes, rest[len(steps) :]
        waiting = len(rest)
        if report.stopped and waiting:  # one count of what did not go
            report = replace(report, unsent=report.unsent + waiting)
        text = report.text()
        # Of two orders in one result the model followed the last: told to do nothing more
        # beside a step that waited, it left the step and said it was done (14 of 16 runs).
        # The report knows only of words that kept a step from being sent; what is said after
        # the last one, while the screens settle or are looked at, stops the rest as well.
        idle = bool(report.outcomes) and report.outcomes[-1].did_nothing
        unstopped = waiting and look is not None and not (report.stopped or self._owner_spoke)
        # Told, and no order: the ending is the one there is.
        if waiting and not unstopped and not report.stopped:
            text += (
                f"\n{waiting} more step{'s' if waiting > 1 else ''} waited for a fresh look and "
                f"{'were' if waiting > 1 else 'was'} not sent."
            )
        if not show:
            return ToolOutput(text)
        if look is not None and not rested:
            text += f"\n{_STILL_CHANGING}"
        # A screen that was still moving is shown whole: one instant of it proves nothing.
        shown = await self._shown(text, look, whole=not rested)
        if not shown.images and not _says_nothing_new(shown):
            return shown
        if unstopped:
            steps_left, them = ("1 more step", "it") if waiting == 1 else (
                f"{waiting} more steps", "them")
            ending = _NOT_SURE if idle else _NOT_FINISHED
            note = ending.format(steps=steps_left, them=them)
        elif self._owner_spoke and any(outcome.sent for outcome in report.outcomes):
            note = _AFTER_SPEECH
        elif report.stopped in _CHOOSES_AGAIN and not self._owner_spoke:
            note = _CHOOSE_AGAIN
        elif idle and not (report.stopped or self._owner_spoke):
            note = _OR_CHOOSE_AGAIN
        else:
            note = _AFTER_STOP if report.stopped or self._owner_spoke else _AFTER_BATCH
        return _ended(shown, note)

    def _is_what_was_held(self, held: Held, steps: Sequence[Step]) -> bool:
        """Whether `steps` are the ones the owner was asked about: the same acts in the same
        order, each click on the control that the held one's point is on. The model seldom
        gives one point twice, and `effect` is what it calls the step, `none` before the
        question and `delete` after the yes. With no control at either point, the points
        themselves, a little apart at most."""
        if len(held.steps) != len(steps):
            return False
        then, now = self._runner.landed(held.steps), self._runner.landed(steps)
        for asked, sent, was_on, is_on in zip(held.steps, steps, then, now, strict=True):
            if _act(asked) != _act(sent) or (asked.x is None) != (sent.x is None):
                return False
            if was_on is not None or is_on is not None:
                if was_on != is_on:
                    return False
            elif asked.x is not None and not _is_close(asked, sent):
                return False
        return True

    def _what(self, steps: Sequence[Step]) -> str:
        """The batch as the owner is asked about it and as the audit row has it: a click by
        the label of what needs the yes there, or else of what its point is on."""
        judged, landed = self._runner.names_seen(steps), self._runner.landed(steps)
        named = [
            replace(step, name=asks or (on.name if on is not None else None))
            for step, asks, on in zip(steps, judged, landed, strict=True)
        ]
        return "; ".join(map(describe, named))

    async def _look_after(self, report: Report) -> tuple[Look | None, bool]:
        """A look once the screen is at rest, and whether it came to that."""
        action, display = self._runner.acted_on(report)
        ceiling = _REST_CEILING.get(action, _KEYS_CEILING)
        # Who has just spoken is not kept waiting for a screen that goes on moving.
        rested = await self._looker.settle(display, ceiling, lambda: self._owner_spoke)
        return await self._looker.look(force=True), rested

    async def _shown(self, text: str, look: Look | None, *, whole: bool = False) -> ToolOutput:
        """`text` with the look, which counts as given from here: its pictures and which
        is which, or that the screens are as in the last ones; with `whole`, always the
        pictures."""
        if look is None:
            return ToolOutput(f"{text}\n{_NO_PICTURE}")
        look = await self._new_to_them(look, whole=whole)
        self.look_given(look)
        images = tuple(ImageBlock(picture, "image/jpeg") for picture in look.pictures)
        return ToolOutput(f"{text}\n{look.note}", images=images)

    async def _new_to_them(self, look: Look, *, whole: bool = False) -> Look:
        """`look` without its pictures when every display is as the model was last given it
        (`look.shows_nothing_new`). As it is unless that is switched on, in a session whose
        model has been given none, and when the displays are others than then. Off the event
        loop: two stills of each display are decoded."""
        theirs = self._theirs
        if not self._skip_same or whole or theirs is None or theirs[0] != look.seen.displays:
            return look
        if not theirs[1] or len(theirs[1]) != len(look.seen.pictures):
            return look  # nothing to compare, and no thread to find that out on
        try:
            same = await asyncio.to_thread(shows_nothing_new, look, theirs[1])
        except Exception:
            log.warning("desktop: could not compare a look with the last one given", exc_info=True)
            return look
        return replace(look, pictures=(), note=NOTHING_NEW) if same else look

    def owner_spoke(self) -> None:
        self._owner_spoke = self._words_ran_on = True

    def new_request(self) -> None:
        held = self._confirmations.pending()
        if held is not None and not self._words_ran_on:
            if held.spoken_since:
                # A second utterance, and the model took the first for no yes: it is over,
                # and this one gets its look.
                self._confirmations.take()
            else:
                held.spoken_since = True
        self._words_ran_on = False
        self._batches = 0
        self._last_sent = None
        self._runner.new_request()
        self._owner_spoke = False  # for a call that never reached `run`

    def new_session(self) -> None:
        """A new voice session: its model has seen no pictures and asked no question."""
        self._looker.reset()
        self._runner.given(Seen())
        self._theirs, self._spared = None, 0
        self._confirmations.take()
        self.new_request()

    def confirmation_pending(self) -> bool:
        return self._confirmations.pending() is not None

    async def look_for_speech(self) -> Look | None:
        # Not under a batch being sent, whose own look follows it and whose points are on
        # the pictures before; nor under a held one, which a yes is matched to by what the
        # look it was asked on found at its points.
        if self._running or self.confirmation_pending():
            return None
        look = await self._looker.look()
        return None if look is None else await self._new_to_them(look)

    def look_given(self, look: Look) -> None:
        # Also one without pictures: the screens are as the model has them, and what the look
        # found is the newest there is. What the next look is compared with stays the stills
        # that were sent.
        self._runner.given(look.seen, look.front)
        if look.pictures:
            self._theirs = look.seen.displays, look.seen.pictures
        else:
            self._spared += 1

    def spared(self) -> int:
        return self._spared

    async def shown_after_open(self, content: str) -> ToolOutput | None:
        # Its result had no pictures, and two seconds later a click and cmd+v went out on those
        # from before the application came forward. Settled as after this tool's own `open`.
        if self._running or self.confirmation_pending():  # as `look_for_speech`
            return None
        await self._looker.settle(None, _REST_CEILING["open"], lambda: self._owner_spoke)
        look = await self._looker.look(force=True)
        if look is None:
            return None
        return _ended(await self._shown(content, look), _AFTER_BATCH)

    async def aclose(self) -> None:
        """Ends the threads. `ToolRunner.aclose` calls it at shutdown."""
        self._runner.close()
        self._looker.close()


def _ended(shown: ToolOutput, note: str) -> ToolOutput:
    """A result that brought a look, with what to do next: by its pictures, or by the last
    ones the model has where the screens are as those and it brings none."""
    if _says_nothing_new(shown):
        note = note.removeprefix(_NOW)
        for said, instead in _WITHOUT_PICTURES:
            note = note.replace(said, instead)
    return replace(shown, content=f"{shown.content}\n{note}", images_in_result=True)


def _says_nothing_new(shown: ToolOutput) -> bool:
    return not shown.images and shown.content.endswith(NOTHING_NEW)


def _plan(arguments: Mapping[str, Any]) -> Mapping[str, Any]:
    """Without `confirmed`, which is no part of what would be sent."""
    if not isinstance(arguments, Mapping):
        return arguments
    return {key: value for key, value in arguments.items() if key != "confirmed"}


def _is_pointed(step: Step) -> bool:
    return step.x is not None and step.action in ("click", "double_click", "right_click")


def _act(step: Step) -> Step:
    """What would be done and with what, without where and without `effect`."""
    return replace(step, effect="none", x=None, y=None, display=None)


def _is_close(one: Step, other: Step) -> bool:
    """Two points on nothing that are one: on the same display, `_SAME_SPOT` apart at most."""
    assert None not in (one.x, one.y, other.x, other.y)
    return (one.display or 1) == (other.display or 1) and (
        abs(one.x - other.x) <= _SAME_SPOT and abs(one.y - other.y) <= _SAME_SPOT
    )
