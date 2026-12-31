"""One voice session kept set up and silent, so a wake word does not wait for one.

Measured on the owner's resident (2026-12-29..31, 29 rounds): `setupComplete` came a
median 1.05 s after the wake word and the first reply 1.78 s after it. The handshake
already runs beside the audio engine (`daemon/voice/preopen.py`); what is left of it can
only go away by having happened before the owner called.

`VoiceStandby` holds at most one session whose setup is done and to which nothing the
owner said or did has been sent: no microphone audio, no context, no turn. The one thing
it does send is a scrap of digital silence now and then (`KEEPALIVE_SECONDS`).
`daemon/app.py:run_voice` asks for it with the setup it has just assembled, and gets it
only if that is the setup the session was opened with - an edited persona, a changed
tool list, or a standing instruction or a fact that changed while it waited means a fresh
session, so the promise that an edit lands on the next turn holds (docs/adr/0027).

The same comparison is made each time the session is kept alive (`current`), so a
memory saved while it waits replaces it within `KEEPALIVE_SECONDS` and not at the wake
word.

It is not a conversation and nothing here treats it as one: no session id, no record,
nothing to settle. Those begin in `VoiceConversation.run`, for the conversation that
takes it.

**Every doubt falls back to dialling**, which is what every round did before:

* **A sleeping Mac leaves sockets that look open.** `time.monotonic` stops while a Mac
  sleeps and the wall clock does not, so the two drifting apart *is* the sleep, and the
  session is dropped. Nothing is opened again until the machine has stayed awake for
  `AWAKE_SECONDS`: a sleeping Mac surfaces for some ten seconds at a time, all night, and
  would otherwise open a session on every one of them.
* **A changed network** leaves the same thing with no sleep to see, so the session has to
  answer a ping before it is handed over.
* **The server ends a connection after about ten minutes**, so one is replaced at
  `ROTATE_SECONDS`, the new one opened before the old is closed.

Knows nothing of Gemini, the persona or the tools: `build` is handed in by `app.py`.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

logger = logging.getLogger(__name__)

TICK_SECONDS = 5.0
"""How often the held session is looked at."""

ROTATE_SECONDS = 480.0
"""Age at which a held session is replaced. Under the documented ten-minute connection."""

KEEPALIVE_SECONDS = 60.0
"""How often the held session is told it is still wanted. Gemini closes one that has been
sent nothing for about 120 s (3 of 3, 2026-12-31), long before `ROTATE_SECONDS`."""

AWAKE_SECONDS = 30.0
"""How long the machine must have been awake after a sleep before one is opened."""

SLEPT_SECONDS = 2.0
"""Drift between the wall clock and the monotonic one that counts as a sleep. A clock
correction can look the same; it costs one reopened session."""

ALIVE_SECONDS = 0.5
"""How long the session has to answer a ping when it is asked for. Past this, dialling a
new one is about as fast."""

RETRY_SECONDS = 30.0
RETRY_MAX_SECONDS = 600.0

Build = Callable[[], Awaitable[tuple[Any, Any]]]
"""Assembles the current setup and an unopened session carrying it: `(setup, session)`.
The setup is only ever compared for equality."""

Current = Callable[[], Awaitable[Any]]
"""The setup a session opened now would carry, and nothing opened."""


class VoiceStandby:
    """At most one opened, unused session, and the rules for trusting it."""

    def __init__(
        self,
        build: Build,
        *,
        current: Current | None = None,
        wall: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._build = build
        self._current = current
        """Asked each time the held session is kept alive. A memory saved by text, or by
        the pass that follows a conversation, changes the setup while a session waits;
        found only at the wake word, that costs the owner the handshake this exists to
        spare. None: only `take` compares."""
        self._wall = wall
        self._monotonic = monotonic
        self._drift = wall() - monotonic()
        self._held: tuple[Any, Any, float] | None = None
        self._kept_at = 0.0
        self._in_use = False
        self._failures = 0
        self._not_before = 0.0
        self._closing: set[asyncio.Task[None]] = set()
        self._stopped = ""
        self.opened = 0
        """Sessions opened since boot, logged with each: what a bill is read against."""

    def describe(self) -> str:
        """For `/health`."""
        if self._stopped:
            return f"stopped: {self._stopped}"
        if self._in_use:
            return f"in a conversation, {self.opened} opened"
        if self._held is None:
            return f"nothing held, {self.opened} opened"
        return f"ready, {self._monotonic() - self._held[2]:.0f}s old, {self.opened} opened"

    async def run(self) -> None:
        """Keep one ready until cancelled, and close it on the way out."""
        try:
            while True:
                await self.tick()
                if self._stopped:
                    return
                await asyncio.sleep(TICK_SECONDS)
        finally:
            held, self._held = self._held, None
            if held is not None:
                self._close(held[1])
            if self._closing:
                await asyncio.wait(self._closing, timeout=ALIVE_SECONDS)

    async def tick(self) -> None:
        if self._slept():
            self._drop("the machine slept")
            self._not_before = self._monotonic() + AWAKE_SECONDS
        if self._in_use or self._monotonic() < self._not_before:
            return
        if self._held is not None and self._monotonic() - self._held[2] < ROTATE_SECONDS:
            if self._monotonic() - self._kept_at < KEEPALIVE_SECONDS:
                return
            held = self._held
            changed = await self._changed(held)
            if self._held is not held:
                return  # taken while that was read: it is a conversation's now
            if changed:
                self._drop("the setup changed")
            elif await self._kept(held) or self._in_use:
                return
        session = None
        try:
            setup, session = await self._build()
            await session.__aenter__()
        except asyncio.CancelledError:
            if session is not None:
                self._close(session)
            raise
        except Exception as exc:  # noqa: BLE001 - a round dials for itself without this
            if session is not None:
                self._close(session)
            if getattr(exc, "permanent", False):
                self._drop("a new one was refused for good")
                self._stopped = str(exc)
                logger.error("voice standby: stopped, retrying cannot help: %s", exc)
                return
            wait = min(RETRY_SECONDS * 2**self._failures, RETRY_MAX_SECONDS)
            self._failures += 1
            self._not_before = self._monotonic() + wait
            logger.warning("voice standby: could not open one, again in %.0fs: %s", wait, exc)
            return
        self._failures = 0
        self.opened += 1
        if self._in_use:
            # A conversation started while this was opening and has its own session.
            self._close(session)
            return
        self._drop("")
        self._held = (setup, session, self._monotonic())
        self._kept_at = self._monotonic()
        logger.info("voice standby: ready (%d opened since boot)", self.opened)

    async def take(self, setup: Any) -> Any:
        """The held session if it is still what a new one would be, else None.

        Either way nothing is opened again until `release`: the caller is about to hold
        a conversation, on this session or on one it dials.
        """
        self._in_use = True
        slept = self._slept()
        held, self._held = self._held, None
        if held is None:
            why = "none was ready"
        elif slept:
            why = "the machine slept"
        elif held[0] != setup:
            why = "the setup changed"
        elif not await self._answers_or_close(held[1]):
            why = "it no longer answers"
        else:
            return held[1]
        if held is not None:
            self._close(held[1])
        logger.info("voice standby: not used, %s", why)
        return None

    def release(self) -> None:
        """The conversation is over; `tick` may open the next one."""
        self._in_use = False

    async def _answers_or_close(self, session: Any) -> bool:
        try:
            return bool(await session.alive(ALIVE_SECONDS))
        except asyncio.CancelledError:
            # Nobody holds it any more: not `run`, and not the caller being cancelled.
            self._close(session)
            raise
        except Exception:  # noqa: BLE001 - whatever it was, dial instead
            return False

    async def _changed(self, held: tuple[Any, Any, float]) -> bool:
        """Whether a session opened now would carry another setup than the held one.
        One that cannot be read is no reason to open another: `take` asks again."""
        if self._current is None:
            return False
        try:
            return bool(await self._current() != held[0])
        except Exception:  # noqa: BLE001 - the wake word compares for itself
            logger.debug("voice standby: could not read the current setup", exc_info=True)
            return False

    async def _kept(self, held: tuple[Any, Any, float]) -> bool:
        """Tell the held session it is still wanted; drop it if it cannot be told."""
        self._kept_at = self._monotonic()
        try:
            async with asyncio.timeout(ALIVE_SECONDS):
                await held[1].keepalive()
        except Exception as exc:  # noqa: BLE001 - replaced by the caller
            if self._held is held:
                self._drop(f"the server ended it ({exc})")
            return False
        return True

    def _slept(self) -> bool:
        drift = self._wall() - self._monotonic()
        slept = drift - self._drift > SLEPT_SECONDS
        self._drift = drift
        return slept

    def _drop(self, why: str) -> None:
        held, self._held = self._held, None
        if held is None:
            return
        if why:
            logger.info("voice standby: dropped, %s", why)
        self._close(held[1])

    def _close(self, session: Any) -> None:
        """Beside the caller, never in front of it: closing a dead socket waits for an
        answer that is not coming, and a wake word may be waiting on this."""

        async def close() -> None:
            try:
                await session.__aexit__(None, None, None)
            except Exception:  # noqa: BLE001 - it is being thrown away
                logger.debug("voice standby: closing a session failed", exc_info=True)

        task = asyncio.create_task(close(), name="voice-standby-close")
        self._closing.add(task)
        task.add_done_callback(self._closing.discard)
