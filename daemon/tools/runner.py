"""Decide, execute, record. One place, so no caller can skip a step.

The conversation loop hands over the tool calls a model asked for and gets back
results to feed it, approval requests to show the owner, and notices to put in
front of them. It never talks to a tool or to the policy directly - that is what
keeps "every executed call is audited" true by construction rather than by review.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from time import perf_counter
from typing import Any, Protocol

from daemon.face import FaceBus
from daemon.llm.base import ImageBlock, ToolCall, ToolSpec
from daemon.tools.base import (
    Executable,
    Registry,
    Tool,
    ToolError,
    ToolOutput,
    ToolResult,
    canonical_arguments,
)
from daemon.tools.command_gate import ASK_AGAIN, ASK_FIRST, DELETES, NAME_ALL, CommandGate
from daemon.tools.policy import VOICE_TURN, Approval, Claimed, Command, ToolPolicy
from daemon.tools.schema import VOICE_DELEGATED_TOOL_NAMES

logger = logging.getLogger(__name__)

AUDIT_EXCERPT = 500
"""Characters of tool output kept in the audit row. Enough to recognise what
happened; the full output was already given to the model and, when it mattered,
shown to the owner."""


STARTED = "started; how it ended was not recorded"
"""The excerpt of a row whose tool has not come back. It stays when the tool took the
daemon down with it."""


class AuditStore(Protocol):
    """The slice of `memory.store.Store` the runner needs."""

    def record_tool_call(
        self,
        *,
        tool: str,
        arguments: str,
        preview: str,
        verdict: str,
        mode: str,
        reason: str,
        origin: str,
        channel: str,
        sender_id: str | None,
        ran: bool = False,
        ok: bool | None = None,
        output_excerpt: str | None = None,
        elapsed_ms: int | None = None,
        now: datetime | None = None,
    ) -> int: ...

    def finish_tool_call(
        self,
        row_id: int,
        *,
        ok: bool,
        output_excerpt: str,
        elapsed_ms: int,
        now: datetime | None = None,
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class TurnContext:
    """Who this turn belongs to, for the origin gate and the audit row."""

    origin: str
    channel: str
    sender_id: str | None
    commands: CommandGate | None = None
    """What this conversation has read, and the command waiting for a yes. `Companion`
    always gives one."""
    remembered: Callable[[str, Mapping[str, Any]], bool] | None = None
    """Whether a call is the one a standing instruction in force rests on
    (`Companion.remembered_call`). Such a call is not held for what was read."""
    kind: str = ""
    """What sort of turn this is, when that changes what may run:
    `policy.WAKE_TURN` or `policy.VOICE_TURN`. It is not written to the audit row,
    where `channel` already says it."""


@dataclass(slots=True)
class Outcome:
    results: list[ToolResult] = field(default_factory=list)
    """One per call, in order, to hand back to the model."""
    approvals: list[Approval] = field(default_factory=list)
    """Calls the owner has to authorise before anything happens.

    What actually ran is not carried back for the reply: the owner's ground-truth
    record of every executed call is the `tool_calls` audit row (`daemon tools log`),
    not a line folded into the model's prose. `_run` writes that row for every call.
    """
    brought_outside: bool = False
    """A tool ran whose result may not be the owner's words."""


AfterCall = Callable[[ToolCall, ToolResult], Awaitable[None]]
"""What `ToolRunner.execute` awaits as each call finishes."""


class ToolRunner:
    def __init__(
        self, registry: Registry, policy: ToolPolicy, audit: AuditStore, face: FaceBus | None = None
    ) -> None:
        self._registry = registry
        self._policy = policy
        self._audit = audit
        self._face = face

    def specs(self) -> tuple[ToolSpec, ...]:
        return self._registry.specs()

    def __len__(self) -> int:
        return len(self._registry)

    async def aclose(self) -> None:
        """Release what the tools hold. Never raises - this runs during shutdown,
        alongside whatever else the lifespan is unwinding."""
        for tool in self._registry.closeables():
            try:
                await tool.aclose()
            except Exception:
                logger.exception("closing tool %s failed", getattr(tool, "spec", tool))

    def claim(self, command: Command, *, sender_id: str) -> Claimed | None:
        """Spend an approval code. A passthrough on purpose: the loop holds one
        reference, to the runner, so `execute` can never be reachable by a caller
        that could not also have audited it."""
        return self._policy.claim(command, sender_id=sender_id)

    async def execute(
        self, calls: Sequence[ToolCall], context: TurnContext, *, after: AfterCall | None = None
    ) -> Outcome:
        """Run one round of tool calls, in the order the model asked for them.

        Restores the activity state the tool call found, rather than assuming idle.
        This is important because tool execution happens inside a turn that is already
        `thinking` — dropping to idle afterwards would read as the daemon giving up
        mid-reply.

        `after` is awaited with each call and its result as that call finishes,
        before the next one starts: what the caller writes down about a call is
        then on record for the call that follows it in the same round.
        """
        if self._face is None:
            return await self._execute(calls, context, after)
        before = self._face.state.activity
        self._face.set_activity("working")
        try:
            return await self._execute(calls, context, after)
        finally:
            self._face.set_activity(before)

    async def _execute(
        self, calls: Sequence[ToolCall], context: TurnContext, after: AfterCall | None = None
    ) -> Outcome:
        """Run one round of tool calls, in the order the model asked for them.

        Sequential rather than concurrent, and that is a decision rather than an
        oversight: these calls touch one filesystem, a model that asks to write a
        file and then read it back means those two in that order, and there is no
        latency budget here worth the reordering risk.
        """
        outcome = Outcome()
        for call in calls:
            tool = self._registry.get(call.name)
            if tool is None:
                # Names come from the model, so this is a hallucinated tool rather
                # than a broken registry. Told, not raised: the model can recover.
                available = ", ".join(
                    name
                    for name in self._registry.names()
                    # A voice turn is not told about what it may not run there.
                    if not (context.kind == VOICE_TURN and name in VOICE_DELEGATED_TOOL_NAMES)
                )
                outcome.results.append(
                    ToolResult(
                        call_id=call.id,
                        name=call.name,
                        content=f"there is no tool called {call.name!r}. Available: {available}",
                        ok=False,
                    )
                )
                continue
            result = await self._one(tool, call, context, outcome)
            outcome.results.append(result)
            if after is not None:
                await after(call, result)
        # After the round: the model wrote these calls before it saw any of the results.
        if outcome.brought_outside and context.commands is not None:
            context.commands.read_outside()
        return outcome

    async def _one(
        self, tool: Tool, call: ToolCall, context: TurnContext, outcome: Outcome
    ) -> ToolResult:
        decision = self._policy.decide(
            tool,
            call.arguments,
            origin=context.origin,
            # The same channel that goes in the audit column, so a grant scoped to
            # one channel is matched on the value the row will later say it was
            # matched on.
            channel=context.channel,
            turn_kind=context.kind,
        )
        preview = _preview(tool, call.arguments)

        if decision.verdict == "deny":
            self._audit.record_tool_call(
                tool=call.name,
                arguments=canonical_arguments(call.arguments),
                preview=preview,
                verdict="deny",
                mode=self._policy.mode,
                reason=decision.reason,
                origin=context.origin,
                channel=context.channel,
                sender_id=context.sender_id,
            )
            logger.info(
                "tool.deny tool=%s origin=%s: %s", call.name, context.origin, decision.reason
            )
            return ToolResult(
                call_id=call.id,
                name=call.name,
                content=f"refused: {decision.reason}",
                ok=False,
            )

        if decision.verdict == "ask":
            approval = self._policy.request(
                tool,
                call.arguments,
                channel=context.channel,
                # The gate above guarantees this turn is the owner's, so a missing
                # sender id would mean the loop passed an inconsistent context.
                sender_id=context.sender_id or "",
                preview=preview,
            )
            self._audit.record_tool_call(
                tool=call.name,
                arguments=canonical_arguments(call.arguments),
                preview=preview,
                verdict="ask",
                mode=self._policy.mode,
                reason=decision.reason,
                origin=context.origin,
                channel=context.channel,
                sender_id=context.sender_id,
            )
            if approval is None:
                return ToolResult(
                    call_id=call.id,
                    name=call.name,
                    content="this needs the owner's approval and I could not ask for it",
                    ok=False,
                )
            outcome.approvals.append(approval)
            return ToolResult(
                call_id=call.id,
                name=call.name,
                content=(
                    f"waiting: I have asked the owner to approve `{preview}`. "
                    "Nothing has run. Tell them it is waiting and stop here - the "
                    "result will come back separately once they answer."
                ),
                ok=False,
            )

        why = ""
        confirmed = call.arguments.get("confirmed") is True
        if (
            context.commands is not None
            and hasattr(tool, "asks_after_outside_content")
            and _would_start(tool, call.arguments)
            and tool.asks_after_outside_content(call.arguments)
        ):
            destroys = hasattr(tool, "destroys") and tool.destroys(call.arguments)
            remembered = context.remembered is not None and context.remembered(
                call.name, call.arguments
            )
            why = context.commands.must_wait(
                preview, confirmed=confirmed, destroys=destroys, remembered=remembered
            )
        if why:
            self._audit.record_tool_call(
                tool=call.name,
                arguments=canonical_arguments(call.arguments),
                preview=preview,
                verdict="ask",
                mode=self._policy.mode,
                reason=f"held for a yes: {why}",
                origin=context.origin,
                channel=context.channel,
                sender_id=context.sender_id,
            )
            ask = ASK_FIRST.format(what=preview, tool=call.name, why=why)
            if why == DELETES:
                ask = f"{ask} {NAME_ALL}"
            return ToolResult(
                call_id=call.id,
                name=call.name,
                content=f"{ask} {ASK_AGAIN}" if confirmed else ask,
                ok=False,
            )

        result = await self._run(
            tool, call.id, call.name, call.arguments, decision.reason, context
        )
        # A failure too: its message can be the other side's. Not a command that never began.
        result = _with_class_declaration(tool, result)
        if result.brings_outside_content and _would_start(tool, call.arguments):
            outcome.brought_outside = True
        return result

    async def resume(self, claimed: Claimed, context: TurnContext) -> ToolResult:
        """Run a call the owner has just approved.

        The fingerprint is re-checked here rather than trusted from the row: the
        arguments travelled through the database and back, and the binding is the
        only thing that makes an approval an approval.
        """
        tool = self._registry.get(claimed.tool)
        if tool is None:
            return ToolResult(
                call_id="approved",
                name=claimed.tool,
                content=f"{claimed.tool} is no longer available",
                ok=False,
            )
        if not self._policy.verify(claimed.tool, claimed.arguments, claimed.fingerprint):
            self._audit.record_tool_call(
                tool=claimed.tool,
                arguments=canonical_arguments(claimed.arguments),
                preview=claimed.preview,
                verdict="deny",
                mode=self._policy.mode,
                reason="the approved call and the stored fingerprint disagree",
                origin=context.origin,
                channel=context.channel,
                sender_id=context.sender_id,
            )
            return ToolResult(
                call_id="approved",
                name=claimed.tool,
                content="that approval does not match the call it was issued for",
                ok=False,
            )
        result = await self._run(
            tool, "approved", claimed.tool, claimed.arguments, "approved by the owner", context
        )
        return _with_class_declaration(tool, result)

    async def _run(
        self,
        tool: Tool,
        call_id: str,
        name: str,
        arguments: Mapping[str, Any],
        reason: str,
        context: TurnContext,
    ) -> ToolResult:
        # Before the tool, not after: a command can kill this process or lock the
        # database, and then the one run worth asking about was the one with no row.
        # If this raises, nothing has run.
        row_id = self._audit.record_tool_call(
            tool=name,
            arguments=canonical_arguments(arguments),
            preview=_preview(tool, arguments),
            verdict="allow",
            mode=self._policy.mode,
            reason=reason,
            origin=context.origin,
            channel=context.channel,
            sender_id=context.sender_id,
            ran=True,
            output_excerpt=STARTED,
        )
        started = perf_counter()
        ok = True
        images: tuple[ImageBlock, ...] = ()
        inside = outside = False
        cancelled: asyncio.CancelledError | None = None
        try:
            raw = await tool.run(arguments)
            if isinstance(raw, ToolOutput):
                content, images = raw.content, raw.images
                inside, outside = raw.images_in_result, raw.brings_outside_content
            else:
                content, images = raw, ()
        except ToolError as exc:
            # The tool's own refusal or failure: expected, and the message is
            # written for the model.
            ok, content = False, str(exc)
        except Exception as exc:
            # A bug in a tool, or an MCP server falling over. One tool must not end
            # the turn, so it is reported as a failed call and logged with a
            # traceback for whoever has to fix it.
            logger.exception("tool %s raised", name)
            ok, content = False, f"{name} failed unexpectedly: {exc}"
        except asyncio.CancelledError as exc:
            # Shutdown, or a session that ended while the tool ran. What it had already
            # done to the machine is done, so the row is written before this goes on.
            cancelled = exc
            ok = False
            content = f"cancelled; part of it may have happened. {exc}".rstrip()
        elapsed_ms = int((perf_counter() - started) * 1000)

        # A file name that is not UTF-8 arrives as a lone surrogate, which sqlite refuses.
        excerpt = content[:AUDIT_EXCERPT].encode("utf-8", "backslashreplace").decode()
        self._audit.finish_tool_call(
            row_id, ok=ok, output_excerpt=excerpt, elapsed_ms=elapsed_ms
        )
        logger.info("tool.ran tool=%s ok=%s ms=%d", name, ok, elapsed_ms)
        if cancelled is not None:
            raise cancelled
        return ToolResult(
            call_id=call_id, name=name, content=content, ok=ok, elapsed_ms=elapsed_ms,
            images=images, images_in_result=inside, brings_outside_content=outside,
            ran=True,
        )


def _with_class_declaration(tool: Tool, result: ToolResult) -> ToolResult:
    """The result saying what its tool's class says of every result, as well as
    what the tool said of this one - so a reader of the result (the action record)
    needs no tool to ask."""
    if result.brings_outside_content or not getattr(tool, "brings_outside_content", False):
        return result
    return replace(result, brings_outside_content=True)


def _would_start(tool: Tool, arguments: Mapping[str, Any]) -> bool:
    """False for a command its own tool refuses, which is told so rather than asked about."""
    try:
        return not isinstance(tool, Executable) or bool(tool.argv(arguments))
    except ToolError:
        return False


def _preview(tool: Tool, arguments: Mapping[str, Any]) -> str:
    """A tool's own one-line preview, or something usable if it raises.

    Previews are shown to the owner in an approval request, so a tool whose preview
    throws on odd arguments must not take the approval path down with it.
    """
    try:
        return tool.preview(arguments)
    except Exception:
        logger.exception("preview failed for %s", tool.spec.name)
        return f"{tool.spec.name}({canonical_arguments(arguments)[:120]})"
