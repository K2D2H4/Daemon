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

from daemon.desktop.confirm import Confirmations
from daemon.desktop.look import Look, Looker
from daemon.desktop.plan import (
    PlanError,
    Step,
    asks_first,
    cut_for_fresh_look,
    describe,
    desktop_parameters,
    parse_batch,
)
from daemon.desktop.runner import BatchRunner, Report
from daemon.llm.base import ImageBlock, ToolSpec
from daemon.tools.base import Risk, ToolError, ToolOutput
from daemon.tools.schema import DESKTOP_TOOL_NAME

_ASK_FIRST = (
    "Not sent. This would {what}. Ask the owner, in one short sentence, whether to go "
    "ahead, and then wait. Do not call desktop again for this: it will be done when they "
    "say yes."
)
_OLD_NUMBER = "Not sent: that number is from an older picture."
_NEW_PICTURES = "These are the screens now. Use a number drawn on them."
_NOT_FOUND = "Not sent. Tell the owner you could not find it, and ask what to press."
_NO_PICTURE = "No picture of the screens could be taken, so you cannot see what they show now."
_BUSY = "Not sent: another batch is still running. Wait for its result."
_REPEATED = (
    "Not sent: this is the batch that was just sent, with the same steps. If the newest "
    "pictures show it is needed once more, call again."
)


class DesktopControl(Protocol):
    """What the voice conversation is handed."""

    def owner_spoke(self) -> None:
        """Stops the running batch before its next step."""
        ...

    def new_request(self) -> None:
        """The owner has asked for something new. A held batch stays held: the answer to
        its question is itself a new turn."""
        ...

    def confirmation_pending(self) -> bool: ...
    def owner_answered(self, utterance: str) -> Mapping[str, Any] | None:
        """On a yes, the arguments of the held batch, good for one run. None otherwise,
        and nothing is held any more. Go through `Companion.run_held_desktop`, which runs
        them and leaves the audit row."""
        ...

    async def look_for_speech(self) -> Look | None:
        """What to show the model when the owner starts to speak; None when it has
        already seen it, or when a new look would do harm."""
        ...


class DesktopTool:
    """Implements `Tool` and `DesktopControl`."""

    risk: Risk = "guarded"

    def __init__(
        self,
        runner: BatchRunner,
        *,
        looker: Looker,
        confirmations: Confirmations,
        settle_seconds: float = 0.35,
        max_batches: int = 20,
    ) -> None:
        self._runner = runner
        self._looker = looker
        self._confirmations = confirmations
        self._settle_seconds = settle_seconds
        self._max_batches = max_batches
        self._running = False
        self._owner_spoke = False
        # The held batch as it was called, and the one the owner said yes to. The latter
        # is known by identity, so no call the model makes can be taken for it.
        self._held: Mapping[str, Any] | None = None
        self._approved: Mapping[str, Any] | None = None
        # Of this spoken request.
        self._batches = 0
        self._last_sent: tuple[Step, ...] | None = None
        self._old_numbers = 0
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
            return "; ".join(describe(step) for step in parse_batch(arguments))
        except PlanError as error:
            return f"desktop, not a valid batch: {error}"

    async def run(self, arguments: Mapping[str, Any]) -> ToolOutput:
        if self._running:
            return ToolOutput(_BUSY)
        self._running, self._owner_spoke = True, False
        try:
            return await self._run(arguments)
        finally:
            self._running = False

    async def _run(self, arguments: Mapping[str, Any]) -> ToolOutput:
        approved = self._approved is not None and arguments is self._approved
        self._approved = None
        if not approved:
            self._batches += 1
            if self._batches > self._max_batches:
                return ToolOutput(
                    f"Not sent: that is {self._max_batches} batches for one request. Stop, "
                    "tell the owner how far you got, and ask how to go on."
                )
        try:
            batch = parse_batch(arguments)
        except PlanError as error:
            raise ToolError(str(error)) from error
        steps, waiting = cut_for_fresh_look(batch)

        if not approved:
            self._drop_hold()
            if batch == self._last_sent:
                self._last_sent = None
                return ToolOutput(_REPEATED)
            names = await self._runner.names(steps)
            if any(map(asks_first, steps, names)):
                what = _what(steps, names)
                self._confirmations.hold(steps, what)
                self._held = dict(arguments)
                return ToolOutput(_ASK_FIRST.format(what=what))

        report = await self._runner.run(steps, should_stop=lambda: self._owner_spoke)
        # With `how`, a step that was not confirmed may have arrived all the same.
        touched = any(outcome.sent or outcome.how for outcome in report.outcomes)
        self._last_sent = batch if touched else None
        if report.stopped == "stale_picture":
            return await self._old_number(report)
        text = report.text()
        if waiting:
            text += (
                f"\n{waiting} more step{'s wait' if waiting > 1 else ' waits'} for a fresh "
                "look: decide again on the new pictures."
            )
        if not touched:
            return ToolOutput(text)
        await asyncio.sleep(self._settle_seconds)
        return self._shown(text, await self._looker.look(force=True))

    async def _old_number(self, report: Report) -> ToolOutput:
        """One fresh look per request; after that the owner is asked. The live numbers are
        never listed: the model would pick one without looking."""
        sent = tuple(outcome for outcome in report.outcomes if outcome.sent)
        before = [Report(sent, "", 0).text()] if sent else []
        self._old_numbers += 1
        if self._old_numbers > 1:
            return ToolOutput("\n".join([*before, _NOT_FOUND]))
        if sent:
            await asyncio.sleep(self._settle_seconds)
        look = await self._looker.look(force=True)
        text = _OLD_NUMBER if look is None else f"{_OLD_NUMBER} {_NEW_PICTURES}"
        return self._shown("\n".join([*before, text]), look)

    def _shown(self, text: str, look: Look | None) -> ToolOutput:
        if look is None:
            return ToolOutput(f"{text}\n{_NO_PICTURE}")
        images = tuple(ImageBlock(picture, "image/jpeg") for picture in look.pictures)
        return ToolOutput(f"{text}\n{look.note}", images=images)

    def owner_spoke(self) -> None:
        self._owner_spoke = True

    def new_request(self) -> None:
        self._batches = self._old_numbers = 0
        self._last_sent = None

    def new_session(self) -> None:
        """A new voice session: its model has seen no pictures and asked no question."""
        self._looker.reset()
        self._drop_hold()
        self._approved = None
        self.new_request()

    def confirmation_pending(self) -> bool:
        return self._confirmations.pending() is not None

    def owner_answered(self, utterance: str) -> Mapping[str, Any] | None:
        held, self._held = self._held, None
        self._approved = held if self._confirmations.answer(utterance) is not None else None
        return self._approved

    async def look_for_speech(self) -> Look | None:
        # A look ends the numbers before it: those of a batch being sent, whose own look
        # follows it, and those of the held batch this may be the owner's yes to.
        if self._running or self.confirmation_pending():
            return None
        return await self._looker.look()

    async def aclose(self) -> None:
        """Ends the threads. `ToolRunner.aclose` calls it at shutdown."""
        self._runner.close()
        self._looker.close()

    def _drop_hold(self) -> None:
        self._confirmations.answer("")
        self._held = None


def _what(steps: Sequence[Step], names: Sequence[str | None]) -> str:
    """The batch as the owner is asked about it, a numbered control by its own name."""
    return "; ".join(
        describe(replace(step, name=name) if step.mark is not None and name else step)
        for step, name in zip(steps, names, strict=True)
    )
