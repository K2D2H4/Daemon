"""`recall` on the owner's turn: she looks something up in her own records.

Until this, only a proactive wake could search memory (`proactivity/wake_tools.py:
RecallTool`). A turn of the owner's got what Lane 1 happened to put in the prompt and
no way to ask for more, so "어제 기억하라고 했잖아" was answered "기록이 없네요" by a
session that could not look (docs/design/2026-12-31-living-memory-design.md).

One tool name on two kinds of turn, like `web_search` (docs/CONTRACTS.md 10). The two
share the engine - `daemon/memory/recall.py` - and differ in what they may show:

  * the wake's shows everything recall holds, forwards included, inside a fence, and
    declares that it brings outside content in;
  * **this one shows only what the owner or the daemon wrote**: the owner's and her
    own lines, what she did (a call's arguments, never its result), facts that did
    not come from relayed text, and notes on people. `MemoryRecall.lookup(...,
    trusted_only=True)` is where each exclusion is made, by column.

That is why `brings_outside_content` is False here, and it is the property the rest
depends on: "그때 말한 페이지 열어 줘" is a lookup and then a command in the same
turn, and a command waits for a yes after anything that brings outside text in
(`tools/command_gate.py`). A lookup that could return a forwarded message would
have to be one of those.

No model call (docs/CONTRACTS.md 2): one embedding of the question, then sqlite.
That is also why it runs directly on a voice turn instead of going through
`delegate_task` the way `web_search` does.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Any

from daemon import clock
from daemon.llm.base import ToolSpec
from daemon.memory import timeparse
from daemon.tools.base import Risk, ToolError

if TYPE_CHECKING:
    from daemon.memory.recall import Hit, MemoryRecall

NAME = "recall"

RECALL_ITEM_CHARS = 300
"""Characters of one row's text. The same bound the wake's tool uses."""

NOTHING = "(찾지 못했다)"

KINDS: dict[str, frozenset[str]] = {
    "all": frozenset({"message", "action", "fact", "history", "note"}),
    "conversation": frozenset({"message", "action"}),
    "facts": frozenset({"fact", "history"}),
    "people": frozenset({"note"}),
}

WHEN_FORMS = (
    "`when` was not understood. It reads: 오늘, 어제, 그제, 이번 주, 지난주, 지지난주, "
    "이번 달, 지난달, 3일 전, 2주 전, 2달 전, 12월, 12월 말, 12월 30일, 2026-12-30. "
    "Leave it out to search every day."
)

_WHO = {"owner": "사장님", "assistant": "나"}
_ENDED = {"expired": "만료", "retired": "내림"}
_PREVIEW_CHARS = 120


class OwnerRecall:
    """Implements the `Tool` protocol in daemon/tools/base.py."""

    risk: Risk = "safe"
    brings_outside_content = False
    """See the module docstring: what it returns is the owner's and the daemon's own."""
    spec = ToolSpec(
        name=NAME,
        description=(
            "Search your own records: earlier conversations with the owner, what you "
            "did for them (the tools you ran and with what arguments), what you know "
            "about them including things that are no longer true, and your notes on "
            "people. Use it before you say you do not remember or have no record of "
            "something, and when the owner refers to something from before "
            '("어제 말한 그 페이지", "지난번에 뭐라고 했지?", "김철수가 누구였지?"). '
            "`query` is the words to look for. `when` keeps the search to some days "
            '("어제", "지난주", "2026-12-30"); with `when` and little to match, you get '
            "that day's conversation in order. Each line starts with when and in "
            "which conversation it was: `사장님:` is what the owner said, `나:` is what "
            "you said, `실행` is a tool you ran, `사실` is something you know, `이력` "
            "is something that stopped being true, `인물` is a note on a person."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for."},
                "when": {
                    "type": "string",
                    "description": 'Optional. Which days: "어제", "지난주", "2026-12-30".',
                },
                "kind": {
                    "type": "string",
                    "enum": list(KINDS),
                    "description": (
                        "Optional. `conversation`: what was said and done. `facts`: "
                        "what you know and what ended. `people`: notes on people. "
                        "Default `all`."
                    ),
                },
            },
            "required": ["query"],
        },
    )

    def __init__(self, recall: MemoryRecall) -> None:
        self._recall = recall

    def preview(self, arguments: Mapping[str, Any]) -> str:
        query = _one_line(arguments.get("query", ""), _PREVIEW_CHARS)
        when = _one_line(arguments.get("when") or "", _PREVIEW_CHARS)
        return f"{NAME}: {query} ({when})" if when else f"{NAME}: {query}"

    async def run(self, arguments: Mapping[str, Any]) -> str:
        query = arguments.get("query")
        if not isinstance(query, str):
            raise ToolError("`query` must be a string: the words to look for.")
        query = " ".join(query.split())
        kind = arguments.get("kind") or "all"
        if not isinstance(kind, str) or kind not in KINDS:
            raise ToolError(f"`kind` must be one of {', '.join(KINDS)}.")
        now = clock.now()
        span = None
        when = arguments.get("when")
        if when is not None and when != "":
            if not isinstance(when, str):
                raise ToolError(WHEN_FORMS)
            span = timeparse.date_range(when, clock.local(now))
            if span is None:
                raise ToolError(WHEN_FORMS)
        if not query and span is None:
            raise ToolError("`query` is empty. Say what to look for, or which days with `when`.")

        hits = await self._recall.lookup(query, when=span, trusted_only=True)
        local_now = clock.local(now)
        lines = [_line(hit, local_now) for hit in hits if hit.kind in KINDS[kind]]
        return "\n".join(lines) or NOTHING


def _line(hit: Hit, now: datetime) -> str:
    text = _one_line(hit.text, RECALL_ITEM_CHARS)
    if hit.kind == "message":
        where = f" · {hit.session_id}" if hit.session_id else ""
        return f"- [{_stamp(hit.at, now)}{where}] {_WHO.get(hit.who, hit.who)}: {text}"
    if hit.kind == "action":
        return f"- [{_stamp(hit.at, now)} · 실행] {hit.who} {text}"
    if hit.kind == "fact":
        label = "지시" if hit.who == "instruction" else "사실"
        return f"- [{label} #{hit.ref}] {text}"
    if hit.kind == "history":
        return f"- [이력 #{hit.ref} · {_ENDED.get(hit.who, hit.who)}] {text}"
    return f"- [인물 {hit.who}] {text}"


def _stamp(at: datetime | None, now: datetime) -> str:
    """The owner's local time, with the year only when it is not this one."""
    if at is None:
        return "?"
    local = clock.local(at)
    return f"{local:%m/%d %H:%M}" if local.year == now.year else f"{local:%Y/%m/%d %H:%M}"


def _one_line(value: object, limit: int) -> str:
    flat = " ".join(str(value).split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"
