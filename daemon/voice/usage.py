"""What the server of a live voice session says it counted, as running totals.

A session's cost is in these and nothing here logged them: a look at three displays is
about 13,000 image tokens, and nobody could say how many of those a session was billed
for. One line a turn would be chatter, so the totals and the largest single report are
kept and said once, when the session ends (`daemon/app.py`, beside the turn count).

Numbers only. No content, no key and no id is read out of a report.

The shapes are the documented ones, read from the references on 2026-12-31:

  * Gemini Live: a server message "may have a `usageMetadata` field" beside its one
    other field (`LiveUsageMetadata`: `promptTokenCount`, `cachedContentTokenCount`,
    `responseTokenCount`, `toolUsePromptTokenCount`, `thoughtsTokenCount`,
    `totalTokenCount`, and `promptTokensDetails` as `[{modality, tokenCount}]`).
  * OpenAI Realtime: `response.done` carries `response.usage` (`input_tokens`,
    `output_tokens`, `total_tokens`, `input_token_details` with `text_tokens`,
    `audio_tokens`, `image_tokens` and `cached_tokens`).

What a report *covers* is not something this module knows. Google's pricing notes say a
turn is charged for everything in the context window; the reports seen so far on
`gemini-live-1` came one a turn and held the image tokens of one look where three had
been sent (daemon/MEASURED.md). `largest` is here to settle that: if the context is
counted again each turn it grows through a session, and if not it stays the size of a
turn.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

_SHOWN_FIRST = ("image", "audio", "text")


def _count(value: Any) -> int:
    """A token count as the wire may give it: a number, or an int64 as a string."""
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(value, 0)
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return 0


@dataclass(slots=True)
class Usage:
    """Totals over one session. Never raises on a report it cannot read: it counts what
    is there."""

    reports: int = 0
    prompt: int = 0
    """Input tokens, summed over the reports."""
    by_kind: dict[str, int] = field(default_factory=dict)
    """Of `prompt`, by what it was: `image`, `audio`, `text` and whatever else the
    server names. Empty when no report said."""
    cached: int = 0
    response: int = 0
    other: int = 0
    """Tokens the server counted beside the prompt and the response: a tool-use prompt,
    thoughts."""
    largest: int = 0
    """The most input tokens in one report."""
    last: int | None = None
    """The input tokens of the newest report, None before the first."""

    def _add(self, prompt: int, response: int, cached: int, other: int,
             kinds: Mapping[str, int]) -> None:
        self.reports += 1
        self.prompt += prompt
        self.response += response
        self.cached += cached
        self.other += other
        self.largest = max(self.largest, prompt)
        self.last = prompt
        for kind, tokens in kinds.items():
            if tokens:
                self.by_kind[kind] = self.by_kind.get(kind, 0) + tokens

    def add_gemini(self, usage: Any) -> None:
        """One `usageMetadata` of the Live wire."""
        if not isinstance(usage, Mapping):
            return
        kinds: dict[str, int] = {}
        details = usage.get("promptTokensDetails")
        for detail in details if isinstance(details, list) else ():
            if not isinstance(detail, Mapping):
                continue
            kind = str(detail.get("modality") or "unnamed").lower()
            kinds[kind] = kinds.get(kind, 0) + _count(detail.get("tokenCount"))
        self._add(
            _count(usage.get("promptTokenCount")),
            _count(usage.get("responseTokenCount")),
            _count(usage.get("cachedContentTokenCount")),
            _count(usage.get("toolUsePromptTokenCount")) + _count(usage.get("thoughtsTokenCount")),
            kinds,
        )

    def add_openai(self, usage: Any) -> None:
        """The `usage` of one Realtime `response.done`."""
        if not isinstance(usage, Mapping):
            return
        details = usage.get("input_token_details")
        details = details if isinstance(details, Mapping) else {}
        kinds = {
            kind: _count(details.get(f"{kind}_tokens")) for kind in _SHOWN_FIRST
        }
        self._add(
            _count(usage.get("input_tokens")),
            _count(usage.get("output_tokens")),
            _count(details.get("cached_tokens")),
            0,
            kinds,
        )

    def describe(self) -> str:
        """For the end of a session. A server that reported nothing is said to have, and
        not shown as zeros."""
        if not self.reports:
            return "the server reported no usage"
        kinds = [kind for kind in _SHOWN_FIRST if kind in self.by_kind]
        kinds += sorted(kind for kind in self.by_kind if kind not in _SHOWN_FIRST)
        split = ", ".join(f"{kind} {self.by_kind[kind]}" for kind in kinds)
        parts = [
            f"prompt {self.prompt} tokens ({split or 'not said by kind'})",
            f"response {self.response}",
        ]
        if self.cached:
            parts.append(f"cached {self.cached}")
        if self.other:
            parts.append(f"tool use and thoughts {self.other}")
        parts.append(f"largest prompt in one of {self.reports} report(s) {self.largest}")
        return ", ".join(parts)
