"""The rails code keeps on a wake. Everything else is her judgement.

Three (docs/adr/0024, design section 2): the owner's word - `journal.Quiet`, checked
where a message is sent - no voice into a call or a meeting, and two fuses. This
module holds the last two.

The fuses are breakers for a bug or a loop, not targets: a normal day is far under
both. They count per *local* day, the way a person counts "today".
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from daemon.memory.log import utc_iso
from daemon.memory.store import Store
from daemon.proactivity.base import Delivery, Reading
from daemon.proactivity.gate import focus_app, local_day_start
from daemon.proactivity.journal import Journal

MAX_MESSAGES_PER_DAY = 30
MAX_WAKES_PER_DAY = 100

Channel = Literal["telegram", "voice", "both"]
"""Where she asked for a message to go. `voice_route` turns it into a `Delivery`."""


def messages_today(store: Store, now: datetime) -> int:
    """How many `say`/`offer` went out this local day, up to `now`. The old
    pipeline's rows have other kinds and are not counted."""
    latest = utc_iso(now)
    return sum(
        1
        for row in store.utterances_since(since=local_day_start(now))
        if row["kind"] in {"say", "offer"} and row["spoken_at"] <= latest
    )


def wakes_today(journal: Journal, now: datetime) -> int:
    """How many wakes this local day has had, up to `now`."""
    return sum(1 for entry in journal.day(now.astimezone().date()) if entry.at <= now)


def voice_route(
    channel: Channel, reading: Reading, *, voice_enabled: bool
) -> tuple[Delivery, str | None]:
    """Where a message actually goes, and why if that is not where she asked.

    Voice goes out only when every probe *said* the way is clear and the owner is
    there to hear it: the mic and the speaker free, the output not muted, no call or
    meeting app in front, the owner at the keyboard, the screen not locked. A probe
    that could not answer is `None`, and `None` is not `False` - that goes for the
    foreground app too, which is `None` only when its probe failed. An ignored text
    costs nothing; a voice into a meeting is the accident (docs/PLAN.md 6.4), and a
    line spoken at zero volume or to an empty room counts as delivered and never
    reaches the owner.
    """
    if channel == "telegram":
        return "telegram", None
    why = _in_the_way(reading, voice_enabled=voice_enabled)
    if why is not None:
        return "telegram", why
    return ("local_speaker" if channel == "voice" else "both"), None


def _in_the_way(reading: Reading, *, voice_enabled: bool) -> str | None:
    if not voice_enabled:
        return "voice is switched off"
    for name, value, busy in (
        ("mic", reading.mic_busy, "the mic is in use"),
        ("output", reading.output_busy, "the speaker is in use"),
        ("mute", reading.output_muted, "the output is muted"),
    ):
        if value is None:
            return f"the {name} state could not be read"
        if value:
            return busy
    if reading.foreground_app is None:
        return "the foreground app could not be read"
    marker = focus_app(reading.foreground_app)
    if marker is not None:
        return f"a call or meeting app is in front ({marker})"
    at_keyboard = reading.at_keyboard
    if at_keyboard is None:
        return "whether the owner is at the machine could not be read"
    if not at_keyboard:
        return "the owner is away from the machine"
    if reading.screen_locked:
        return "the screen is locked"
    return None
