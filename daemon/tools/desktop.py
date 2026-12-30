"""The `desktop` tool: drives the owner's Mac by voice, one batch of steps per look.

What a step is and how it is sent is `daemon/desktop/`; this is what the model gets back,
and the batch that waits for the owner's yes
(docs/superpowers/specs/2026-12-29-desktop-control-design.md §2, §3 and §5).
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Protocol

from daemon.desktop.confirm import Confirmations, Held
from daemon.desktop.driver import Control
from daemon.desktop.look import Look, Looker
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

_ASK_FIRST = (
    "Not sent. This would {what}. Ask the owner, in one short sentence, whether to go "
    "ahead, and then wait. If they clearly say yes, call desktop again with the same steps "
    "and confirmed set to true. If they say no, or anything unclear, do not call: tell them "
    "nothing was done."
)
_OLD_NUMBER = "Not sent: that number is from an older picture."
_HAVE_PICTURES = (
    "Find it in the newest pictures you have and use the number drawn there with its name; if it "
    "has none, send its name with x and y."
)
_NEW_PICTURES = (
    "These are the screens now. Use a number drawn on them with its name; if what you want has "
    "none, send its name with x and y."
)
_NOT_FOUND = "Not sent. Tell the owner you could not find it, and ask what to press."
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
# Told to send the step now, the model pressed the button of that name in the dialog that had
# opened over the owner's (8 of 11 times).
_NOT_THE_SAME = (
    "Not sent yet: {steps}, beginning with {what}. The screen changed: that control is gone, "
    "covered, moved, in a window that is no longer in front, or not the only one of its name "
    "any more. One of that name on these pictures is not necessarily the one the owner meant. If "
    "they show something the owner did not ask about, such as a dialog or another window, tell "
    "the owner what appeared and ask what to do. Press only if they plainly show what the owner "
    "asked for."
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
# Not one pixel of its display: the press may well have shown on another.
_OR_CHOOSE_AGAIN = (
    "These are the owner's screens now. If they show that what the owner asked for is done, say "
    "what happened and do nothing more; if not, choose again from them."
)
_STILL_CHANGING = "The screen was still changing when these pictures were taken."
_NO_PICTURE = "No picture of the screens could be taken, so you cannot see what they show now."
_FRONT_CHANGED = "Not done: the window in front changed while waiting. Nothing was sent."
_FRONT_UNREAD = "Not sent: the Mac did not say which window is in front. Tell the owner."
_BUSY = "Not sent: another batch is still running. Wait for its result."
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
        """That one has been sent to the model: it may be held back for a while, or dropped."""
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
    ) -> None:
        self._runner = runner
        self._looker = looker
        self._confirmations = confirmations
        self._max_batches = max_batches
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
        self._old_numbers = 0
        self._shown_numbers = False  # in this session
        self.spec = ToolSpec(
            name=DESKTOP_TOOL_NAME,
            description=(
                "Control the owner's computer: open apps and folders, click, scroll, type "
                "and press keys, on what the newest pictures of the screens show. Send "
                "the steps that can be done on those pictures; the result comes back with "
                "new ones."
            ),
            parameters=desktop_parameters(),
        )

    def preview(self, arguments: Mapping[str, Any]) -> str:
        try:
            steps = self._runner.read(parse_batch(_plan(arguments), self._runner.same_control))
            return _what(steps, self._runner.names_seen(steps))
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
        parsed = batch
        batch = self._runner.read(parsed)  # a number that is not its name is forgotten here
        steps, waiting = cut_for_fresh_look(batch)
        decided_on = self._runner.changes  # a look that began earlier may still come

        yes = False
        if held is not None and held.spoken_since:
            # Whether a yes is to what was held is never settled by the model's own wording: here
            # a number counts only when its label is the name.
            strictly = self._runner.read(parsed, strict=True)
            yes = _acts(held.steps) == _acts(cut_for_fresh_look(strictly)[0])
            if yes:
                batch = strictly
                steps, waiting = cut_for_fresh_look(batch)
        held_front = held.front if held is not None and yes else None
        if held is not None and held_front is not None:
            # Not `has_old_number`: nothing has looked since these were held, and if
            # something did the runner stops at that step.
            front = await self._runner.front()
            if front != held_front:
                return ToolOutput(_FRONT_UNREAD if front is None else _FRONT_CHANGED)
            # The name that comes with a number this time may say that it is something else. A
            # number alone is the one that was asked about by its name, and so is one that comes
            # with the very name it was held with.
            said = [
                step
                for step, asked in zip(steps, held.steps, strict=True)
                if step.mark is not None and step.name not in (None, asked.name)
            ]
            if why_not := self._runner.misaimed(said, strict=True):
                self._last_sent = None
                return ToolOutput(f"Not sent: {why_not}.")
            steps, decided_on = held.steps, self._held_on  # as asked, with every name
        else:
            if batch == self._last_sent:
                self._last_sent = None
                self._runner.allow_again()
                # On a screen that has changed a click is the next one: of the row, say, that has
                # come to where the last one was. A text would only be typed twice.
                clicks = all(step.action in _CLICKS_ONLY for step in batch)
                if not clicks or await self._runner.is_as_it_was(*self._sent_on):
                    return ToolOutput(_REPEATED)
            names = await self._runner.names(steps)
            asks = any(map(asks_first, steps, names))
            front = await self._runner.front() if asks else None
            unfound = await self._runner.unfound(steps) if asks else ""
            # Nothing is awaited between this and the hold. An old number is never asked
            # about: there is no saying what it would press, and a yes could not press it.
            if self._runner.has_old_number(steps):
                self._last_sent = None
                return await self._old_number(Report((), "stale_picture", len(steps)))
            # Nor a point on other pictures than the model has: the yes would be wasted.
            if asks and (why_not := self._runner.not_on_theirs(steps, decided_on)):
                self._last_sent = None
                look = await self._looker.look(force=True)
                shown = self._shown(f"Not sent: {why_not}.", look)
                if look is None:
                    return shown
                text = f"{shown.content}\n{_CHOOSE_AGAIN}"
                return replace(shown, content=text, images_in_result=True)
            # Nor one the pictures do not bear out, nor a name that nothing in front has alone.
            if asks and (why_not := self._runner.misaimed(steps) or unfound):
                self._last_sent = None
                return ToolOutput(f"Not sent: {why_not}.")
            if asks:
                if front is None:
                    return ToolOutput(_FRONT_UNREAD)
                what = _what(steps, names)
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
        look, and is sent from here as long as each click is on a control the model has seen
        and that is surely the same one: asked to choose it again on the new pictures, the
        model said it was done, or pressed the button beside it (12 of 16 runs)."""
        seen = self._runner.seen()  # what the model decided the batch on
        done: tuple[StepOutcome, ...] = ()
        asked = front is not None
        rest = batch[len(steps) :]
        changed: Control | None = None  # what the next click was aimed at, if not the same now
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
            if report.stopped == "stale_picture":
                return await self._old_number(report)
            self._sent_on = seen, self._runner.acted_on(report)[1]
            look, rested = None, True
            show = touched or report.stopped == "picture_changed"
            if show:
                look, rested = await self._look_after(report)
                decided_on, asked = self._runner.changes, False
                if look is not None:
                    report = await self._runner.judged(report)
            if not rest or look is None or report.stopped or self._owner_spoke:
                break
            steps, _ = cut_for_fresh_look(rest)
            if why_not := self._runner.wrong_number(steps[0], seen):
                refused = StepOutcome(steps[0], False, "", why_not)
                report = Report((*report.outcomes, refused), "misaimed", len(steps) - 1)
                rest = rest[len(steps) :]
                break
            again = await self._runner.aim_again(steps, seen)
            if isinstance(again, Control):
                changed = again
                break
            # The click has its control's name now. What needs a yes is not asked about
            # from here: the model sends it, and is told to ask.
            if again is None or any(asks_first(step, None) for step in (*steps, *again[0])):
                break
            steps, front = again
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
        # Not on top of a click that may have missed, unless the daemon can say what changed.
        go_on = unstopped and (changed is not None or not idle)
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
        shown = self._shown(text, look)
        if not shown.images:
            return shown
        if unstopped:
            steps_left, them = ("1 more step", "it") if waiting == 1 else (
                f"{waiting} more steps", "them")
            if changed is not None:
                what = describe(Step(rest[0].action, "none", name=changed.name))
                note = _NOT_THE_SAME.format(steps=steps_left, what=what)
            else:
                ending = _NOT_FINISHED if go_on else _NOT_SURE
                note = ending.format(steps=steps_left, them=them)
        elif self._owner_spoke and any(outcome.sent for outcome in report.outcomes):
            note = _AFTER_SPEECH
        elif report.stopped in _CHOOSES_AGAIN and not self._owner_spoke:
            note = _CHOOSE_AGAIN
        elif idle and not (report.stopped or self._owner_spoke):
            note = _OR_CHOOSE_AGAIN
        else:
            note = _AFTER_STOP if report.stopped or self._owner_spoke else _AFTER_BATCH
        return replace(shown, content=f"{shown.content}\n{note}", images_in_result=True)

    async def _old_number(self, report: Report) -> ToolOutput:
        """The live numbers are never listed: the model would pick one without looking.

        The first time, nothing new is shown. The model answers a result before pictures
        sent after it can reach it, from the newest it has: a look here makes those
        numbers old as well (17 of 19 sessions that met an old number called again with
        one of those). The second time there is a fresh look, the third is a call that may have
        crossed it, and after that the owner is asked."""
        sent = tuple(outcome for outcome in report.outcomes if outcome.sent)
        before = [Report(sent, "", 0).text()] if sent else []
        self._old_numbers += 1
        if self._old_numbers > 3:
            return ToolOutput("\n".join([*before, _NOT_FOUND]))
        if not sent and self._shown_numbers and self._old_numbers != 2:
            # Unless the newest look was never handed over: then the newest it has are old.
            if self._runner.has_newest():
                return ToolOutput(f"{_OLD_NUMBER} {_HAVE_PICTURES}")
        look, _ = await self._look_after(report) if sent else (
            await self._looker.look(force=True), True)
        text = _OLD_NUMBER if look is None else f"{_OLD_NUMBER} {_NEW_PICTURES}"
        return self._shown("\n".join([*before, text]), look)

    async def _look_after(self, report: Report) -> tuple[Look | None, bool]:
        """A look once the screen is at rest, and whether it came to that."""
        action, display = self._runner.acted_on(report)
        ceiling = _REST_CEILING.get(action, _KEYS_CEILING)
        # Who has just spoken is not kept waiting for a screen that goes on moving.
        rested = await self._looker.settle(display, ceiling, lambda: self._owner_spoke)
        return await self._looker.look(force=True), rested

    def _shown(self, text: str, look: Look | None) -> ToolOutput:
        if look is None:
            return ToolOutput(f"{text}\n{_NO_PICTURE}")
        self._shown_numbers = True
        self.look_given(look)
        images = tuple(ImageBlock(picture, "image/jpeg") for picture in look.pictures)
        return ToolOutput(f"{text}\n{look.note}", images=images)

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
        self._batches = self._old_numbers = 0
        self._last_sent = None
        self._runner.new_request()
        self._owner_spoke = False  # for a call that never reached `run`

    def new_session(self) -> None:
        """A new voice session: its model has seen no pictures and asked no question."""
        self._looker.reset()
        self._runner.given(Seen())
        self._shown_numbers = False
        self._confirmations.take()
        self.new_request()

    def confirmation_pending(self) -> bool:
        return self._confirmations.pending() is not None

    async def look_for_speech(self) -> Look | None:
        # A look ends the numbers before it: those of a batch being sent, whose own look
        # follows it, and those of the held batch, which a yes has to name again.
        if self._running or self.confirmation_pending():
            return None
        look = await self._looker.look()
        self._shown_numbers |= look is not None
        return look

    def look_given(self, look: Look) -> None:
        self._runner.given(look.seen)

    async def aclose(self) -> None:
        """Ends the threads. `ToolRunner.aclose` calls it at shutdown."""
        self._runner.close()
        self._looker.close()


def _plan(arguments: Mapping[str, Any]) -> Mapping[str, Any]:
    """Without `confirmed`, which is no part of what would be sent."""
    if not isinstance(arguments, Mapping):
        return arguments
    return {key: value for key, value in arguments.items() if key != "confirmed"}


def _acts(steps: Sequence[Step]) -> tuple[Step, ...]:
    """What would be done, without `effect`: that is what the model calls it, and it calls
    a press `none` before the question and `delete` after the yes. Nor the name beside a number,
    which is on one control only."""
    return tuple(
        replace(step, effect="none", name=None if step.mark is not None else step.name)
        for step in steps
    )


def _what(steps: Sequence[Step], names: Sequence[str | None]) -> str:
    """The batch as the owner is asked about it, a control by its own name."""
    numbered = [
        replace(step, name=name) if (step.mark is not None or step.name) and name else step
        for step, name in zip(steps, names, strict=True)
    ]
    return "; ".join(map(describe, _with_names(numbered, names)))


def _with_names(steps: Sequence[Step], names: Sequence[str | None]) -> list[Step]:
    """A point by the name of the control that it means or, where that needs a yes, is on."""
    return [
        replace(step, name=name) if step.x is not None and name else step
        for step, name in zip(steps, names, strict=True)
    ]
