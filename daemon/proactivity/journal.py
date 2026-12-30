"""What every wake did, her later list, and the owner's quiet hold, in markdown.

`memory/proactive/YYYY-MM-DD.md`, one file per *local* day, one block per wake:

    ## 09:00 · scheduled
    - wake `{"at": "2026-12-28T09:00:00+09:00", "trigger": "scheduled", ...}`
    - quiet `{"why": "지금은 회의 중"}`
    - next `{"at": "2026-12-28T10:00:00+09:00", "why": "회의 끝나고"}`

The other labels are `looked`, `hit`, `sent`, `held` and `refused`.

The heading and the label are for the person reading; **only the JSON span is read
back**. Search titles, snippets and her own lines are text other people and a model
wrote, and later prompts read them again, so none of it may be able to start a
heading, a bullet or a second field. `_bullet` escapes every character that could.

The quiet hold is its own file, `memory/proactive/quiet.md`, because it can outlive
several days of journals. Neither is mirrored into sqlite.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Literal, get_args

from daemon.fs import _fsync_dir, open_private_append, secure_dir, write_private_replace

logger = logging.getLogger(__name__)

PROACTIVE_SUBDIR = Path("memory") / "proactive"

SEARCH_GROUND_HOURS = 48
"""How long a search result stays citable as a ground."""

HELD_LOOKBACK = timedelta(days=7)
"""How far back the later list is read. An item held for longer than this drops off."""

SentKind = Literal["say", "offer"]
HoldBy = Literal["owner", "admin"]


@dataclass(frozen=True, slots=True)
class SearchHit:
    id: str
    title: str
    url: str
    snippet: str


@dataclass(frozen=True, slots=True)
class Held:
    id: str
    text: str
    grounds: tuple[str, ...]
    expires_at: datetime


@dataclass(frozen=True, slots=True)
class Sent:
    utterance_id: str
    kind: SentKind
    route: str
    text: str
    why: str
    grounds: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class WakeEntry:
    at: datetime
    trigger: str
    looked: tuple[str, ...] = ()
    hits: tuple[SearchHit, ...] = ()
    sent: tuple[Sent, ...] = ()
    held: tuple[Held, ...] = ()
    refused: tuple[str, ...] = ()
    quiet_why: str = ""
    next_wake_at: datetime | None = None
    next_why: str = ""
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    failed: str = ""


@dataclass(frozen=True, slots=True)
class QuietHold:
    until: datetime
    by: HoldBy
    why: str
    set_at: datetime


def end_of_local_day(now: datetime) -> datetime:
    """The next local midnight after `now`, expressed in UTC."""
    tomorrow = now.astimezone().date() + timedelta(days=1)
    return datetime.combine(tomorrow, time.min).astimezone(UTC)


# --- writing ----------------------------------------------------------------

_UNSAFE_RE = re.compile(r"[`\x7f-\x9f\u2028\u2029\ud800-\udfff]")
"""What `json.dumps(ensure_ascii=False)` leaves raw and must not be: a backtick ends
the span, several of these are line breaks to an editor, and a lone surrogate (which
a model's tool arguments can carry) cannot be encoded as UTF-8 at all."""


def _stamp(value: datetime) -> str:
    # A naive time would be written fine and then refused by every read.
    if value.tzinfo is None:
        raise ValueError(f"the journal needs an aware datetime, got {value!r}")
    return value.isoformat()


def _bullet(label: str, fields: dict[str, Any]) -> str:
    span = json.dumps(fields, ensure_ascii=False, default=_stamp)
    span = _UNSAFE_RE.sub(lambda match: f"\\u{ord(match[0]):04x}", span)
    return f"- {label} `{span}`\n"


def _render(entry: WakeEntry) -> str:
    wake = {
        "at": entry.at,
        "trigger": entry.trigger,
        "model": entry.model,
        "input_tokens": entry.input_tokens,
        "output_tokens": entry.output_tokens,
        "failed": entry.failed,
    }
    bullets = [_bullet("wake", wake)]
    bullets += [_bullet("looked", {"what": what}) for what in entry.looked]
    bullets += [_bullet("hit", asdict(hit)) for hit in entry.hits]
    bullets += [_bullet("sent", asdict(sent)) for sent in entry.sent]
    bullets += [_bullet("held", asdict(held)) for held in entry.held]
    bullets += [_bullet("refused", {"why": why}) for why in entry.refused]
    if entry.quiet_why:
        bullets.append(_bullet("quiet", {"why": entry.quiet_why}))
    if entry.next_wake_at is not None or entry.next_why:
        bullets.append(_bullet("next", {"at": entry.next_wake_at, "why": entry.next_why}))
    local = entry.at.astimezone()
    heading = f"## {local:%H:%M} · {' '.join(entry.trigger.split())}\n"
    # The leading blank line also closes off a block a crash left half-written.
    return "\n" + heading + "".join(bullets)


# --- reading ----------------------------------------------------------------

_BULLET_RE = re.compile(r"^- (\w+) `(\{.*\})`$")


def _text(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("expected a string")
    return value


def _texts(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError("expected a list")
    return tuple(_text(item) for item in value)


def _count(value: Any) -> int:
    if not isinstance(value, int):
        raise ValueError("expected an integer")
    return value


def _when(value: Any) -> datetime:
    moment = datetime.fromisoformat(_text(value))
    if moment.tzinfo is None:
        raise ValueError("expected a UTC offset")
    return moment


def _one_of(value: Any, allowed: Any) -> Any:
    if value not in get_args(allowed):
        raise ValueError("unexpected value")
    return value


_WAKE_FIELDS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "wake": lambda d: {
        "at": _when(d["at"]),
        "trigger": _text(d["trigger"]),
        "model": _text(d["model"]),
        "input_tokens": _count(d["input_tokens"]),
        "output_tokens": _count(d["output_tokens"]),
        "failed": _text(d["failed"]),
    },
    "looked": lambda d: _text(d["what"]),
    "hit": lambda d: SearchHit(
        _text(d["id"]), _text(d["title"]), _text(d["url"]), _text(d["snippet"])
    ),
    "sent": lambda d: Sent(
        _text(d["utterance_id"]),
        _one_of(d["kind"], SentKind),
        _text(d["route"]),
        _text(d["text"]),
        _text(d["why"]),
        _texts(d["grounds"]),
    ),
    "held": lambda d: Held(
        _text(d["id"]), _text(d["text"]), _texts(d["grounds"]), _when(d["expires_at"])
    ),
    "refused": lambda d: _text(d["why"]),
    "quiet": lambda d: _text(d["why"]),
    "next": lambda d: (None if d["at"] is None else _when(d["at"]), _text(d["why"])),
}

_HOLD_FIELDS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "hold": lambda d: QuietHold(
        _when(d["until"]), _one_of(d["by"], HoldBy), _text(d["why"]), _when(d["set_at"])
    ),
}


def _lines(path: Path, loaders: dict[str, Callable]) -> Iterator[tuple[str, Any]]:
    """`(label, value)` per readable bullet, and `("##", None)` per block heading."""
    if not path.exists():
        return
    # Replace, not strict: a write cut inside a character must cost one line, not the day.
    text = path.read_text(encoding="utf-8", errors="replace")
    for number, line in enumerate(text.split("\n"), start=1):
        if line.startswith("## "):
            yield "##", None
            continue
        if not line.strip() or line.startswith("# "):
            continue
        match = _BULLET_RE.match(line)
        try:
            if match is None:
                raise ValueError("not a bullet")
            value = loaders[match[1]](json.loads(match[2]))
        except (ValueError, KeyError, TypeError, RecursionError):
            # The line number only: the line may hold text someone else wrote.
            logger.warning("journal: skipped unreadable line %d of %s", number, path.name)
            continue
        yield match[1], value


def _parse(path: Path) -> list[WakeEntry]:
    blocks: list[list[tuple[str, Any]]] = [[]]
    for label, value in _lines(path, _WAKE_FIELDS):
        if label == "##":
            blocks.append([])
        else:
            blocks[-1].append((label, value))

    entries = []
    for block in blocks:
        if not block:
            continue
        found: dict[str, list[Any]] = {label: [] for label in _WAKE_FIELDS}
        for label, value in block:
            found[label].append(value)
        if not found["wake"]:
            logger.warning("journal: skipped a block with no wake line in %s", path.name)
            continue
        next_at, next_why = found["next"][0] if found["next"] else (None, "")
        entries.append(
            WakeEntry(
                **found["wake"][0],
                looked=tuple(found["looked"]),
                hits=tuple(found["hit"]),
                sent=tuple(found["sent"]),
                held=tuple(found["held"]),
                refused=tuple(found["refused"]),
                quiet_why=found["quiet"][0] if found["quiet"] else "",
                next_wake_at=next_at,
                next_why=next_why,
            )
        )
    return entries


# --- the journal ------------------------------------------------------------


class Journal:
    """Reads and appends the daily files. `now` bounds every query from above, so a
    replay stepping the clock cannot see a wake that has not happened yet."""

    def __init__(self, data_dir: Path) -> None:
        self._dir = data_dir / PROACTIVE_SUBDIR
        self._issued: dict[str, int] = {}

    def path(self, day: date) -> Path:
        return self._dir / f"{day.isoformat()}.md"

    def append(self, entry: WakeEntry) -> None:
        block = _render(entry)
        path = self.path(entry.at.astimezone().date())
        secure_dir(path.parent)
        is_new = not path.exists()
        with open_private_append(path) as handle:
            handle.write(block)
            handle.flush()
            os.fsync(handle.fileno())
        if is_new:
            _fsync_dir(path.parent)

    def day(self, day: date) -> list[WakeEntry]:
        return _parse(self.path(day))

    def next_hit_id(self, now: datetime) -> str:
        return self._next_id("s", now, lambda entry: entry.hits)

    def next_held_id(self, now: datetime) -> str:
        return self._next_id("h", now, lambda entry: entry.held)

    def _next_id(self, kind: str, now: datetime, items: Callable) -> str:
        today = now.astimezone().date()
        prefix = f"{kind}:{today.isoformat()}:"
        # Yesterday's file too: a wake that began before midnight is filed there.
        used = [
            int(tail)
            for day in (today - timedelta(days=1), today)
            for entry in self.day(day)
            for item in items(entry)
            if item.id.startswith(prefix) and (tail := item.id[len(prefix) :]).isdecimal()
        ]
        # `_issued` covers ids handed out to the wake that is not written yet.
        number = max([self._issued.get(prefix, 0), *used]) + 1
        self._issued[prefix] = number
        return f"{prefix}{number}"

    def _between(self, since: datetime, now: datetime) -> list[WakeEntry]:
        day, last = since.astimezone().date(), now.astimezone().date()
        entries = []
        while day <= last:
            entries += [entry for entry in self.day(day) if since <= entry.at <= now]
            day += timedelta(days=1)
        return entries

    def search_hits(self, now: datetime) -> dict[str, SearchHit]:
        since = now - timedelta(hours=SEARCH_GROUND_HOURS)
        return {hit.id: hit for entry in self._between(since, now) for hit in entry.hits}

    def held_open(self, now: datetime) -> list[Held]:
        entries = self._between(now - HELD_LOOKBACK, now)
        cited = {ground for entry in entries for sent in entry.sent for ground in sent.grounds}
        return [
            held
            for entry in entries
            for held in entry.held
            if held.expires_at > now and held.id not in cited
        ]

    def last_next_wake(self) -> tuple[datetime, str] | None:
        for path in sorted(self._dir.glob("????-??-??.md"), reverse=True):
            named = [entry for entry in _parse(path) if entry.next_wake_at is not None]
            if named:
                last = max(named, key=lambda entry: entry.at)
                return last.next_wake_at, last.next_why
        return None


# --- the quiet hold ---------------------------------------------------------


class Quiet:
    """The one hold in force, if any. Read from the file every time, so the owner's
    turn and the wake agree without sharing an object."""

    def __init__(self, data_dir: Path) -> None:
        self._path = data_dir / PROACTIVE_SUBDIR / "quiet.md"

    def current(self, now: datetime) -> QuietHold | None:
        if not self._path.exists():
            return None
        holds = [hold for label, hold in _lines(self._path, _HOLD_FIELDS) if label == "hold"]
        if not holds:
            # Fails closed: a hand edit that breaks the line must not lift the owner's
            # word. `by` is "owner" because the file is theirs. The end moves with `now`,
            # so this lasts until the file is fixed, `set` or `clear`.
            logger.error("journal: %s has no readable hold line; holding", self._path.name)
            why = "quiet.md has no readable hold line; holding until it is fixed or cleared"
            return QuietHold(end_of_local_day(now), "owner", why, now)
        # `set_at` is deliberately not compared: a wake that started just before the
        # owner said "그만" carries an earlier `now` and must still be held.
        return next((hold for hold in holds if hold.until > now), None)

    def set(self, until: datetime | None, *, by: HoldBy, why: str, now: datetime) -> QuietHold:
        hold = QuietHold(end_of_local_day(now) if until is None else until, by, why, now)
        write_private_replace(self._path, "# quiet\n\n" + _bullet("hold", asdict(hold)))
        return hold

    def clear(self) -> bool:
        try:
            self._path.unlink()
        except FileNotFoundError:
            return False
        _fsync_dir(self._path.parent)
        return True
