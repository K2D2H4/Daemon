"""When she wakes: at the time she asked for, or when something happens
(docs/design/2026-12-30-proactivity-design.md 1, docs/adr/0024).

The resident polls this every `POLL_SECONDS`. No model call: a poll that names no
trigger costs a presence read, one query and today's journal file.

The next time itself survives a restart because the journal has it. Everything else
here - what was last listed on the calendar, whether the owner was away - is this
process's own and starts empty.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from typing import Literal

from daemon.proactivity import agenda, rails
from daemon.proactivity.base import Reading
from daemon.proactivity.journal import Journal
from daemon.proactivity.wake import RETRY_AFTER, WakeResult

logger = logging.getLogger(__name__)

Trigger = Literal[
    "boot", "scheduled", "retry", "calendar", "conversation_ended", "owner_returned"
]

MIN_GAP = timedelta(minutes=15)
MAX_GAP = timedelta(hours=6)
"""The bounds on the time she asks for. The events below are not held to `MIN_GAP`;
the day's wake fuse bounds them."""

CONVERSATION_SETTLE = timedelta(minutes=10)
"""How long a conversation has been quiet before it counts as over."""

LONG_IDLE = timedelta(minutes=30)
CALENDAR_LEAD = timedelta(hours=1)
POLL_SECONDS = 60


class WakeSchedule:
    def __init__(self, journal: Journal) -> None:
        self.journal = journal
        """The process's one journal: ids are unique only within one instance, so
        the wake this schedule starts writes through it too."""
        self.last_outcome = "not run yet"
        """`ok`, `failed` or `journal not written`, for `/health`."""
        self._next_at: datetime | None = None
        self._retry = False
        self._last_wake_at: datetime | None = None
        self._events: tuple[agenda.Event, ...] = ()
        self._polled_at: datetime | None = None
        self._was_away = False
        self._fused_on: date | None = None

    def due(
        self,
        *,
        now: datetime,
        reading: Reading,
        last_conversation_at: datetime | None,
    ) -> Trigger | None:
        """Why to wake now, or `None`. Every call is one poll: what it saw is what
        the next one compares against, whatever it answered."""
        since, self._polled_at = self._polled_at, now
        was_away = self._was_away
        self._was_away = (
            reading.idle_seconds is not None
            and reading.idle_seconds >= LONG_IDLE.total_seconds()
        )

        today = now.astimezone().date()
        if rails.wakes_today(self.journal, now) >= rails.MAX_WAKES_PER_DAY:
            if self._fused_on != today:
                self._fused_on = today
                logger.error(
                    "proactive wake: %d wakes today; no more until local midnight",
                    rails.MAX_WAKES_PER_DAY,
                )
            return None

        if self._next_at is None:
            self._restore(now)
            if self._next_at is None:
                return "boot"
        if self._next_at <= now:
            return "retry" if self._retry else "scheduled"
        if since is not None and any(
            since < event.starts_at - CALENDAR_LEAD <= now for event in self._events
        ):
            return "calendar"
        # Once per conversation: the wake it starts is newer than the conversation.
        if (
            last_conversation_at is not None
            and self._last_wake_at is not None
            and last_conversation_at > self._last_wake_at
            and now - last_conversation_at >= CONVERSATION_SETTLE
        ):
            return "conversation_ended"
        if was_away and reading.at_keyboard:
            return "owner_returned"
        return None

    def ran(self, result: WakeResult, now: datetime) -> None:
        """A wake came back, however it went."""
        # A wake that spoke and then failed is not retried - the owner already has
        # its message - and is not `failed` to `/health`; the journal keeps why.
        if result.entry.failed and not result.entry.sent:
            self.failed(now)
            # It may have failed before reading the calendar.
            self._events = result.events or self._events
        else:
            self._retry = False
            self._next_at = min(max(result.next_wake_at, now + MIN_GAP), now + MAX_GAP)
            self._events = result.events
            self.last_outcome = "ok"
        if not result.journalled:
            self.last_outcome = "journal not written"
        self._last_wake_at = result.entry.at

    def failed(self, now: datetime) -> None:
        """A wake did not happen, or ended badly: again in `RETRY_AFTER`, or at
        the next event."""
        self._retry = True
        self._next_at = now + RETRY_AFTER
        self._last_wake_at = now
        self.last_outcome = "failed"

    def _restore(self, now: datetime) -> None:
        """The first poll of a process: what the journal says was asked for."""
        stored = self.journal.last_next_wake()
        if stored is None:
            return
        self._next_at = min(stored[0], now + MAX_GAP)
        today = now.astimezone().date()
        # Two days is enough: a next time still ahead was set under `MAX_GAP` ago.
        entries = [
            entry
            for day in (today - timedelta(days=1), today)
            for entry in self.journal.day(day)
            if entry.at <= now
        ]
        if entries:
            last = max(entries, key=lambda entry: entry.at)
            self._last_wake_at = last.at
            self._retry = bool(last.failed) and not last.sent
