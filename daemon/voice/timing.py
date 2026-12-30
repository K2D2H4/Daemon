"""One clock for the wake word to the first spoken reply, as greppable log lines.

Why this exists: the wait between "벨라" and her answer was diagnosed (2026-12-29)
by lining up timestamps from five different log lines in three modules, two of which
did not exist for the step being asked about - the audio engine's build was only
visible as the gap before `apple audio: engine at ...`, and setupComplete was not
logged at all. The two latency fixes that diagnosis led to (`daemon/voice/preopen.py`,
and the opening sent at setupComplete in `daemon/voice/conversation.py`) are only
arguable against numbers, so every step now says when it happened, measured from the
same origin:

    voice timing: handshake started +0.162s since wake
    voice timing: engine built +1.351s since wake
    ...
    voice timing: turn first audio +0.912s after the speech gate closed

One line per event, a fixed prefix, an offset and nothing else - never transcript
text, never a URL or a header, so a line is safe to paste into an issue as-is.
`time.monotonic`, not the loop's clock: the engine events fire on a CoreAudio worker
thread (`daemon/voice/apple_audio.py`), which has no loop. On the default event loop
the two are the same clock, which is what lets `VoiceConversation` compare them.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

logger = logging.getLogger(__name__)

PREFIX = "voice timing:"
"""What to grep for. One prefix for every line, so a single `grep` reconstructs a
whole wake round in order."""


class VoiceTimeline:
    """Offsets from one origin - the wake word, when there was one.

    Thread-safe by construction: it holds two immutable values and logs, and
    `logging` takes its own lock.
    """

    def __init__(
        self,
        origin: float | None = None,
        *,
        since: str = "wake",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self.origin = clock() if origin is None else origin
        """`time.monotonic()` at the moment being measured from."""
        self.since = since
        """What the origin was, in the line itself: "wake" for a wake round, and
        something else for a session nobody called by name (a proactive line,
        `daemon voice`), so an offset is never read against the wrong zero."""

    def mark(self, event: str) -> None:
        """Log that `event` happened now. Never raises: this is on the audio path."""
        try:
            offset = self._clock() - self.origin
            logger.info("%s %s +%.3fs since %s", PREFIX, event, offset, self.since)
        except Exception:  # pragma: no cover - logging must not cost a conversation
            pass

    def interval(self, event: str, started: float, what: str) -> None:
        """Log `event` as an interval from `started` (a `time.monotonic()` value)
        rather than from the origin - the per-turn latency has its own zero."""
        try:
            logger.info("%s %s +%.3fs after %s", PREFIX, event, self._clock() - started, what)
        except Exception:  # pragma: no cover
            pass
