"""How each message she sent first landed, and the observation the night writes from it
(docs/design/2026-12-30-proactivity-design.md 3).

Three outcomes, each a column on the message's own row: `replied` (with how long it
took), `ignored` once six hours have gone by with nothing from the owner, and
`stopped` when the owner told her to be quiet. The 👍/👎 is the `label` column, set
by the button. An outcome is set once and never rewritten.

`settle` runs before every wake, so what she is shown about her own sends is
current; the nightly reflection settles again and then writes one `origin='system'`
observation per settled message, which is what the weekly persona pass reads.

**The observation is composed from columns only.** The message's text may quote a
web page, and an observation becomes a persona rule: the text never enters one.

Only a wake's messages (`kind` `say` or `offer`) are settled or observed; the old
pipeline's rows are left alone.

Two things this cannot see, both accepted. A wake row's `spoken_at` is the moment the
wake began, not the moment the message left, so a latency runs a few seconds long
and something the owner wrote in those seconds reads as a reply. And one owner
message answers every message still pending from the six hours before it.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta

from daemon.memory.log import from_iso, local_date, utc_iso
from daemon.memory.store import Store

IGNORED_AFTER = timedelta(hours=6)
"""How long a message goes unanswered before it counts as ignored. The one
definition: the wake's context reads it too."""

OPEN_TURN = timedelta(minutes=2)
"""How long an owner message with nothing after it is taken to be a turn still
being answered (`_turn_is_open`). Past it the turn is taken to have died without
a reply, and the message counts."""

_WEEKDAYS = "월화수목금토일"
_GROUND_KINDS = ("event", "thread", "fact", "news")
"""`grounds.GroundKind`. Anything else found in a snapshot is not written down."""


def settle(store: Store, now: datetime) -> dict[str, int]:
    """Give every pending message its outcome, as far as `now` can tell.

    `replied` when the owner said something to her within six hours of it, and no
    later than `now`; `ignored` once the six hours are over. Returns how many of
    each were set.

    A message whose turn is still being answered is not a reply yet, and the
    message it would settle stays pending (`_turn_is_open`).
    """
    counts = {"replied": 0, "ignored": 0}
    for row in store.pending_utterances(now=now):
        spoken = from_iso(row["spoken_at"])
        deadline = spoken + IGNORED_AFTER
        reply = store.first_owner_message_after(spoken, until=min(now, deadline))
        if reply is not None and _turn_is_open(store, reply, now):
            continue
        if reply is not None:
            latency = int((from_iso(reply["ts"]) - spoken).total_seconds())
            counts["replied"] += store.set_utterance_outcome(
                row["id"], "replied", latency_s=latency
            )
        elif now >= deadline:
            counts["ignored"] += store.set_utterance_outcome(row["id"], "ignored")
    return counts


def _turn_is_open(store: Store, message: sqlite3.Row, now: datetime) -> bool:
    """Whether the turn `message` opened may still be running: it is the newest
    row in the log as of `now`, and younger than `OPEN_TURN`.

    The owner's "그만" is an owner message like any other, and the loop writes it
    down before the model is called - seconds before `quiet_until` reaches
    `mark_stopped`. A wake that settled in between would record a reply, and an
    outcome is never rewritten, so the night would write "답장" about the one
    message she was told to stop over. Her answer is recorded only after every
    tool call of the turn, so until a row follows the owner's, nothing is
    concluded from it.

    Typed turns only. A spoken turn's transcript is written at the turn boundary,
    after its tool calls have run (`daemon/tools/memory_tool.py:_turn_row`), so a
    voice row in the log is never a turn that might still call `quiet_until`.
    """
    if message["session_kind"] == "voice" or now - from_iso(message["ts"]) >= OPEN_TURN:
        return False
    # Newest as of `now`: a replay's log runs on past the moment being replayed.
    newest = store.newest_message(until=now)
    return newest is not None and newest["id"] == message["id"]


def mark_stopped(store: Store, now: datetime) -> int:
    """The owner said stop: every message from the last six hours that is still
    pending was told to stop. Returns how many."""
    since = utc_iso(now - IGNORED_AFTER)
    return sum(
        store.set_utterance_outcome(row["id"], "stopped")
        for row in store.pending_utterances(now=now)
        if row["spoken_at"] >= since
    )


def _ground_kinds(row: sqlite3.Row) -> str:
    """The kinds `say`/`offer` resolved her grounds to, from the row's snapshot."""
    snapshot = json.loads(row["gate_snapshot"])
    found = snapshot.get("ground_kinds") if isinstance(snapshot, dict) else None
    if not isinstance(found, list):
        found = []
    kinds = dict.fromkeys(kind for kind in found if kind in _GROUND_KINDS)
    return "+".join(kinds) or "근거 종류 모름"


def _after(seconds: int) -> str:
    minutes = max(1, seconds // 60)
    if minutes < 60:
        return f"{minutes}분"
    hours, rest = divmod(minutes, 60)
    return f"{hours}시간 {rest}분" if rest else f"{hours}시간"


def observation_body(row: sqlite3.Row) -> str:
    """One settled message as a plain observation, from its columns only: the kinds
    of its grounds, the local weekday and time, the route, how it landed, the label.

    `먼저 건 말(news, 화 21:00, telegram) → 3분 뒤 답장`
    """
    local = from_iso(row["spoken_at"]).astimezone()
    outcome = row["outcome"]
    if outcome == "replied":
        latency = row["reply_latency_s"]
        landed = "답장" if latency is None else f"{_after(latency)} 뒤 답장"
    elif outcome == "ignored":
        landed = f"{int(IGNORED_AFTER.total_seconds() // 3600)}시간 무응답"
    elif outcome == "stopped":
        landed = "그만하라고 함"
    else:
        landed = "아직 모름"
    if row["label"] is not None:
        landed += ", 👍" if row["label"] == "good" else ", 👎"
    return (
        f"먼저 건 말({_ground_kinds(row)}, {_WEEKDAYS[local.weekday()]} {local:%H:%M}, "
        f"{row['route']}) → {landed}"
    )


def write_observations(store: Store, now: datetime) -> int:
    """Write one `origin='system'` observation per settled message that has none
    yet, dated the local day the message went out. Returns how many.

    Each row is marked the moment its observation is in, so a run that dies partway
    repeats at most the one it was on.
    """
    written = 0
    for row in store.unobserved_settled_utterances():
        day = local_date(from_iso(row["spoken_at"]))
        store.insert_observation(
            body=observation_body(row),
            observed_from=f"{day}/{day}",
            now=now,
            origin="system",
            confidence=0.5,
        )
        store.mark_utterances_observed([row["id"]])
        written += 1
    return written
