"""When she wakes: her own next time, the three events, the fuse, and a restart.

Real journal files under `tmp_path`, a pinned local zone, and no clock but the one
each test passes in. No model, no network.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from daemon.proactivity import rails
from daemon.proactivity.agenda import Event
from daemon.proactivity.base import Reading
from daemon.proactivity.journal import Journal, Sent, WakeEntry
from daemon.proactivity.wake import WakeResult
from daemon.proactivity.wake_schedule import WakeSchedule

NOW = datetime(2026, 8, 3, 5, 0, tzinfo=UTC)
"""14:00 in Seoul: the middle of a local day."""
MINUTE = timedelta(minutes=1)


@pytest.fixture(autouse=True)
def _seoul(seoul: None) -> None:
    """The journal is one file per local day."""


@pytest.fixture
def journal(tmp_path: Path) -> Journal:
    return Journal(tmp_path)


def due(
    schedule: WakeSchedule,
    now: datetime,
    *,
    idle: float | None = 600.0,
    talked: datetime | None = None,
) -> str | None:
    reading = Reading(at=now, idle_seconds=idle)
    return schedule.due(now=now, reading=reading, last_conversation_at=talked)


def woke(
    at: datetime,
    *,
    after: timedelta = timedelta(hours=3),
    events: tuple[Event, ...] = (),
    failed: str = "",
    journalled: bool = True,
    sent: tuple[Sent, ...] = (),
) -> WakeResult:
    entry = WakeEntry(
        at=at, trigger="scheduled", next_wake_at=at + after, failed=failed, sent=sent
    )
    return WakeResult(entry, at + after, events, journalled=journalled)


def run(schedule: WakeSchedule, journal: Journal, at: datetime, **kwargs) -> None:
    """A wake that happened: its block in the journal, and the schedule told."""
    result = woke(at, **kwargs)
    journal.append(result.entry)
    schedule.ran(result, at)


def started(journal: Journal, **kwargs) -> WakeSchedule:
    """A schedule one wake old, at `NOW`."""
    schedule = WakeSchedule(journal)
    assert due(schedule, NOW) == "boot"
    run(schedule, journal, NOW, **kwargs)
    return schedule


def test_first_poll_after_boot_wakes(journal: Journal) -> None:
    assert due(WakeSchedule(journal), NOW) == "boot"


def test_the_next_wake_comes_when_she_said(journal: Journal) -> None:
    schedule = started(journal, after=timedelta(hours=2))

    assert due(schedule, NOW + timedelta(hours=2) - MINUTE) is None
    assert due(schedule, NOW + timedelta(hours=2)) == "scheduled"


def test_next_wake_survives_a_restart(journal: Journal) -> None:
    journal.append(woke(NOW, after=timedelta(hours=2)).entry)

    schedule = WakeSchedule(journal)

    assert due(schedule, NOW + timedelta(hours=1)) is None
    assert due(schedule, NOW + timedelta(hours=2)) == "scheduled"


def test_a_conversation_after_a_restart_is_measured_from_the_journal(journal: Journal) -> None:
    journal.append(woke(NOW).entry)

    schedule = WakeSchedule(journal)

    assert due(schedule, NOW + 30 * MINUTE, talked=NOW - MINUTE) is None
    assert due(schedule, NOW + 40 * MINUTE, talked=NOW + 20 * MINUTE) == "conversation_ended"


def test_next_wake_is_clamped_to_15_minutes_and_6_hours(journal: Journal) -> None:
    soon = started(journal, after=MINUTE)

    assert due(soon, NOW + 14 * MINUTE) is None
    assert due(soon, NOW + 15 * MINUTE) == "scheduled"

    late = WakeSchedule(Journal(journal.path(NOW.date()).parent / "other"))
    late.ran(woke(NOW, after=timedelta(days=2)), NOW)

    assert due(late, NOW + timedelta(hours=6) - MINUTE) is None
    assert due(late, NOW + timedelta(hours=6)) == "scheduled"


def test_calendar_event_entering_its_next_hour_triggers_once(journal: Journal) -> None:
    meeting = Event("치과", NOW + timedelta(minutes=90))
    schedule = started(journal, events=(meeting,))

    assert due(schedule, NOW + 29 * MINUTE) is None
    assert due(schedule, NOW + 30 * MINUTE) == "calendar"
    run(schedule, journal, NOW + 30 * MINUTE, events=(meeting,))
    assert due(schedule, NOW + 31 * MINUTE) is None


def test_conversation_end_triggers_ten_minutes_later_once(journal: Journal) -> None:
    schedule = started(journal)
    talked = NOW + 5 * MINUTE

    assert due(schedule, talked + 9 * MINUTE, talked=talked) is None
    assert due(schedule, talked + 10 * MINUTE, talked=talked) == "conversation_ended"
    run(schedule, journal, talked + 10 * MINUTE)
    assert due(schedule, talked + 11 * MINUTE, talked=talked) is None


def test_return_from_long_idle_triggers(journal: Journal) -> None:
    schedule = started(journal)

    assert due(schedule, NOW + 31 * MINUTE, idle=1800.0) is None
    assert due(schedule, NOW + 32 * MINUTE, idle=3.0) == "owner_returned"
    assert due(schedule, NOW + 33 * MINUTE, idle=3.0) is None


@pytest.mark.parametrize("before, after", [(1700.0, 3.0), (1800.0, None), (None, 3.0)])
def test_a_short_or_unreadable_absence_is_not_a_return(
    journal: Journal, before: float | None, after: float | None
) -> None:
    schedule = started(journal)

    assert due(schedule, NOW + 31 * MINUTE, idle=before) is None
    assert due(schedule, NOW + 32 * MINUTE, idle=after) is None


def test_failed_wake_retries_after_30_minutes(journal: Journal) -> None:
    schedule = started(journal)

    schedule.failed(NOW + 5 * MINUTE)

    assert due(schedule, NOW + 34 * MINUTE) is None
    assert due(schedule, NOW + 35 * MINUTE) == "retry"


def test_a_wake_that_ended_failed_is_retried_after_30_minutes(journal: Journal) -> None:
    schedule = started(journal)

    run(schedule, journal, NOW + 5 * MINUTE, failed="ProviderError: 503")

    assert schedule.last_outcome == "failed"
    assert due(schedule, NOW + 34 * MINUTE) is None
    assert due(schedule, NOW + 35 * MINUTE) == "retry"


def test_a_failure_is_still_a_retry_after_a_restart(journal: Journal) -> None:
    journal.append(woke(NOW, after=30 * MINUTE, failed="ProviderError: 503").entry)

    assert due(WakeSchedule(journal), NOW + 30 * MINUTE) == "retry"


SPOKEN = (Sent("u1", "say", "telegram", "립싱크는 어떻게 됐어요?", "", ("f:1",)),)


def test_a_wake_that_spoke_and_then_failed_is_not_retried_or_reported_failed(
    journal: Journal,
) -> None:
    schedule = started(journal)

    run(
        schedule,
        journal,
        NOW + 5 * MINUTE,
        after=timedelta(hours=1),
        failed="ProviderError: empty candidate",
        sent=SPOKEN,
    )

    assert schedule.last_outcome == "ok", "/health must not call a wake that spoke failed"
    assert due(schedule, NOW + 35 * MINUTE) is None, "no 30-minute retry"
    assert due(schedule, NOW + 65 * MINUTE) == "scheduled"


def test_a_wake_that_spoke_and_then_failed_is_not_a_retry_after_a_restart(
    journal: Journal,
) -> None:
    journal.append(
        woke(NOW, after=timedelta(hours=1), failed="ProviderError: 503", sent=SPOKEN).entry
    )

    assert due(WakeSchedule(journal), NOW + timedelta(hours=1)) == "scheduled"


def test_failed_wake_retries_on_the_next_event(journal: Journal) -> None:
    meeting = Event("치과", NOW + timedelta(minutes=75))
    schedule = started(journal, events=(meeting,))

    # Failed before it read the calendar: what was listed last time still counts.
    run(schedule, journal, NOW + 5 * MINUTE, failed="ProviderError: 503")

    assert due(schedule, NOW + 14 * MINUTE) is None
    assert due(schedule, NOW + 15 * MINUTE) == "calendar"


def test_a_journal_that_was_not_written_is_named(journal: Journal) -> None:
    schedule = WakeSchedule(journal)
    assert schedule.last_outcome == "not run yet"

    schedule.ran(woke(NOW, journalled=False), NOW)

    assert schedule.last_outcome == "journal not written"


def fill(journal: Journal, first: datetime, count: int) -> None:
    for number in range(count):
        at = first + timedelta(seconds=number)
        journal.append(WakeEntry(at=at, trigger="scheduled", next_wake_at=at + 15 * MINUTE))


def test_hundred_and_first_wake_of_the_day_waits_for_midnight(
    journal: Journal, caplog: pytest.LogCaptureFixture
) -> None:
    fill(journal, NOW - timedelta(hours=1), rails.MAX_WAKES_PER_DAY)
    schedule = WakeSchedule(journal)
    midnight = datetime(2026, 8, 3, 15, 0, tzinfo=UTC)

    with caplog.at_level(logging.ERROR):
        assert due(schedule, NOW) is None
        assert due(schedule, NOW + MINUTE, talked=NOW - 20 * MINUTE) is None
        assert due(schedule, midnight - MINUTE) is None

    assert len([r for r in caplog.records if r.levelno == logging.ERROR]) == 1
    assert due(schedule, midnight) == "scheduled"


def test_fuse_counts_reset_at_local_midnight(journal: Journal) -> None:
    """Review Focus 3: 23:59 in Seoul is full, 00:00 is a new day - in UTC both
    are the afternoon of the 3rd."""
    fill(journal, datetime(2026, 8, 3, 14, 0, tzinfo=UTC), rails.MAX_WAKES_PER_DAY)
    schedule = WakeSchedule(journal)

    assert due(schedule, datetime(2026, 8, 3, 14, 59, tzinfo=UTC)) is None
    assert due(schedule, datetime(2026, 8, 3, 15, 0, tzinfo=UTC)) == "scheduled"


def test_a_long_sleep_yields_one_wake_not_a_burst(journal: Journal) -> None:
    meeting = Event("치과", NOW + timedelta(hours=3))
    schedule = started(journal, events=(meeting,))
    assert due(schedule, NOW + MINUTE, idle=2000.0) is None
    woken = NOW + timedelta(hours=20)

    assert due(schedule, woken, idle=2.0, talked=NOW + 5 * MINUTE) == "scheduled"
    run(schedule, journal, woken)

    assert due(schedule, woken + MINUTE, idle=2.0, talked=NOW + 5 * MINUTE) is None
