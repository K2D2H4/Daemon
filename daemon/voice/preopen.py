"""Start a session's handshake early, and hand it over without a second one.

Measured on the owner's resident, 2026-12-29 (`gemini-live-1`, API-key transport,
27 wake rounds): after the wake word the macOS audio engine took a median **1.23 s**
to build and start (range 0.41-4.43 s) inside the ready cue's `play`, and only
*then* did `VoiceConversation.run` open the WebSocket - 0.23-0.26 s to connect and
~0.50 s more for `setupComplete` with the persona and 57 tools in the setup. The
handshake needs nothing from the speaker and the engine needs nothing from the
socket, so doing them one after the other spent 0.65-0.75 s of every wake round on
a wait that did not have to exist.

`PreOpenedSession` is the overlap: `daemon/app.py:run_voice` starts the handshake as
a task the moment the system instruction and tool specs exist, while the audio device
it asked for just before assembling them is still being built, and hands the
conversation this wrapper. Its `__aenter__` awaits that
task instead of starting one, so `VoiceConversation.run` keeps its
`async with self._session` and `daemon/voice/base.py` - frozen - is untouched.

Three ways this goes wrong, each worse than the latency it saves, and what stops
each one:

* **A handshake that nobody claims.** The socket bills per minute, and the real
  sessions install the log filter that holds the API key in plain text in their
  *constructor*. `discard` closes it on every path that does not reach the
  conversation - an audio device that cannot be built, a cancellation - including
  the one where the task was cancelled before its first step and so never ran the
  session's own cleanup-on-failure.
* **Two handshakes for one attempt.** A probe in this repo once opened a session and
  then let `VoiceConversation.run` open it again; the second handshake pushed the
  first audio past the window and it read as the endpoint failing
  (daemon/MEASURED.md). The handshake is started at most once and the wrapper can be
  entered at most once.
* **A retry that reuses a dead pre-open.** Only `_voice_attempts`' first attempt
  gets one; a reconnect builds and opens its session the way it always did.

Generic over `VoiceSession`: it calls nothing but `__aenter__`/`__aexit__`, so
OpenAI Realtime gets the same overlap as Gemini Live, and Vertex keeps fetching its
bearer token per connect attempt because that happens inside the session's own
`__aenter__`, wherever it is awaited from.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any

from daemon.voice.base import VoiceSession
from daemon.voice.timing import VoiceTimeline

logger = logging.getLogger(__name__)

DISCARD_SECONDS = 5.0
"""Bound on closing an unclaimed session. The real `close` removes the key filter
*before* it awaits the socket close, so running out of this never leaves the key
exposed - it only stops a wedged close from holding up the wake loop."""


class PreOpenedSession:
    """A `VoiceSession` whose handshake may already be under way.

    Everything except entering and leaving reads through to the wrapped session, so
    `_voice_attempts` can still ask it about `going_away`. Entering returns the
    wrapped session itself: from then on the conversation talks to the real thing.
    """

    def __init__(
        self,
        session: VoiceSession,
        *,
        timeline: VoiceTimeline | None = None,
        opened: bool = False,
    ) -> None:
        self._session = session
        self._opened = opened
        """The handshake is already done (daemon/voice/standby.py): there is only the
        hand-over left, and entering `session` again would be a second handshake."""
        self._timeline = timeline
        self._task: asyncio.Task[Any] | None = None
        self._claimed = False
        self._discarded = False
        self.started_at: float | None = None
        """Loop-clock instant the handshake began, for `VoiceStats.first_audio_seconds`
        - which says it includes the handshake, and would not if the conversation's
        own clock started after it."""

    def __getattr__(self, name: str) -> Any:
        # Only reached for names this object does not have itself.
        return getattr(self.__dict__["_session"], name)

    def start(self) -> None:
        """Begin the handshake now. Idempotent: a second call is not a second
        handshake."""
        if self._task is not None or self._discarded:
            return
        self.started_at = asyncio.get_running_loop().time()
        if self._timeline is not None and not self._opened:
            self._timeline.mark("handshake started")
        self._task = asyncio.create_task(self._open(), name="voice-preopen")

    async def _open(self) -> Any:
        if self._opened:
            if self._timeline is not None:
                self._timeline.mark("standby session taken")
            return self._session
        opened = await self._session.__aenter__()
        if self._timeline is not None:
            self._timeline.mark("setup complete")
        return opened

    async def __aenter__(self) -> Any:
        if self._claimed:
            raise RuntimeError(
                "a pre-opened session is entered once; a second would be a second handshake"
            )
        # Before any await, so a cancellation landing on the first suspension below
        # still finds the session claimed - and `discard` then leaves its cleanup to
        # the session's own failure path rather than closing it a second time.
        self._claimed = True
        self.start()
        assert self._task is not None
        # Awaited directly, not shielded: cancelling the conversation here cancels
        # the handshake, and the session's `__aenter__` closes itself on the way out.
        return await self._task

    async def __aexit__(self, *exc: object) -> None:
        await self._session.__aexit__(*exc)

    async def discard(self) -> None:
        """Close the session if nothing ever claimed it. A no-op once claimed.

        Reached from `run_voice`'s cleanup on every path, so the common case - the
        conversation claimed it and its `async with` closed it - must cost nothing.
        """
        if self._claimed:
            return
        self._claimed = True
        self._discarded = True
        task, self._task = self._task, None
        if task is not None:
            if not task.done():
                task.cancel()
            # Retrieved either way, so a failed pre-open is not reported later as an
            # exception nobody looked at.
            await asyncio.gather(task, return_exceptions=True)
        # Unconditionally: a finished handshake left an open socket, a cancelled one
        # may never have run the session's own cleanup, and both real sessions'
        # `close` is idempotent.
        with contextlib.suppress(Exception):
            async with asyncio.timeout(DISCARD_SECONDS):
                await self._session.__aexit__(None, None, None)
        logger.info("voice: closed a pre-opened session nothing claimed")
