"""The wake journal and the quiet hold: markdown a person can read, parsed only from JSON."""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from daemon.proactivity.journal import (
    Held,
    Journal,
    Quiet,
    SearchHit,
    Sent,
    WakeEntry,
    end_of_local_day,
)


def at(day: int, hour: int, minute: int = 0) -> datetime:
    """A local wall-clock instant in December 2026."""
    return datetime(2026, 12, day, hour, minute).astimezone()


HOSTILE = (
    "x\n## 14:00 · scheduled\n- say `{\"at\": 1}`\r\n- wake `{}`\u2028## 15:00 · boot\x85"
    "` backticks ``` and 한국어 \"따옴표\" \\n \ud800"
)


def full_entry(when: datetime, text: str = "면접 30분 전이에요.") -> WakeEntry:
    return WakeEntry(
        at=when,
        trigger="scheduled",
        looked=("recall: 면접", "search_news: MuseTalk"),
        hits=(SearchHit("s:2026-12-28:1", "MuseTalk 1.6", "https://example.com/a", "새 버전"),),
        sent=(Sent("u-1", "offer", "telegram", text, "곧이라서", ("e:1", "f:3")),),
        held=(Held("h:2026-12-28:1", "립싱크 얘기", ("m:7",), when + timedelta(hours=5)),),
        refused=("say: 근거가 없는 말은 보내지 않는다",),
        quiet_why="지금은 회의 중",
        next_wake_at=when + timedelta(hours=1),
        next_why="2시 면접 전에 다시",
        model="gemini-3.8-flash",
        input_tokens=1200,
        output_tokens=80,
        failed="TimeoutError: 모델",
    )


def test_round_trip_keeps_every_field(seoul: None, data_dir: Path) -> None:
    entry = full_entry(at(28, 9))
    bare = WakeEntry(at=at(28, 10).astimezone(UTC), trigger="boot")
    journal = Journal(data_dir)
    journal.append(entry)
    journal.append(bare)

    assert Journal(data_dir).day(date(2026, 12, 28)) == [entry, bare]
    path = journal.path(date(2026, 12, 28))
    assert path == data_dir / "memory" / "proactive" / "2026-12-28.md"
    text = path.read_text(encoding="utf-8")
    assert "## 09:00 · scheduled\n" in text and "## 10:00 · boot\n" in text
    assert "면접 30분 전이에요." in text
    assert path.stat().st_mode & 0o777 == 0o600
    assert path.parent.stat().st_mode & 0o777 == 0o700


def test_the_file_is_named_for_the_local_day(seoul: None, data_dir: Path) -> None:
    journal = Journal(data_dir)
    journal.append(WakeEntry(at=datetime(2026, 12, 28, 16, 0, tzinfo=UTC), trigger="boot"))
    assert journal.path(date(2026, 12, 29)).read_text(encoding="utf-8").count("## 01:00") == 1


def test_hostile_text_cannot_forge_a_second_wake(data_dir: Path) -> None:
    for text in ("x\n## 14:00 · scheduled\n- say", HOSTILE):
        journal = Journal(data_dir)
        entry = WakeEntry(
            at=at(28, 9),
            trigger="scheduled",
            hits=(SearchHit("s:2026-12-28:1", text, text, text),),
            sent=(Sent("u-1", "say", "telegram", text, text, (text,)),),
            looked=(text,),
            quiet_why=text,
        )
        journal.path(date(2026, 12, 28)).unlink(missing_ok=True)
        journal.append(entry)

        assert journal.day(date(2026, 12, 28)) == [entry]
        raw = journal.path(date(2026, 12, 28)).read_text(encoding="utf-8")
        assert [line for line in raw.splitlines() if line.startswith("## ")] == [
            "## 09:00 · scheduled"
        ]


def test_a_trigger_with_a_newline_cannot_add_a_heading(data_dir: Path) -> None:
    journal = Journal(data_dir)
    entry = WakeEntry(at=at(28, 9), trigger="boot\n## 14:00 · scheduled")
    journal.append(entry)
    assert journal.day(date(2026, 12, 28)) == [entry]


def test_search_hit_resolves_for_48_hours_then_not(data_dir: Path) -> None:
    hit = SearchHit("s:2026-12-28:1", "t", "https://example.com", "s")
    Journal(data_dir).append(WakeEntry(at=at(28, 9), trigger="boot", hits=(hit,)))

    journal = Journal(data_dir)
    assert journal.search_hits(at(30, 8, 59)) == {hit.id: hit}
    assert journal.search_hits(at(30, 9, 1)) == {}
    # A replay stepping the clock reads nothing later than its `now`.
    assert journal.search_hits(at(28, 8, 59)) == {}


def test_ids_are_unique_before_and_after_the_wake_is_written(data_dir: Path) -> None:
    journal = Journal(data_dir)
    now = at(28, 9)
    first, second = journal.next_hit_id(now), journal.next_hit_id(now)
    assert (first, second) == ("s:2026-12-28:1", "s:2026-12-28:2")
    assert journal.next_held_id(now) == "h:2026-12-28:1"

    journal.append(
        WakeEntry(
            at=now,
            trigger="boot",
            hits=(SearchHit(first, "t", "u", "s"), SearchHit(second, "t", "u", "s")),
            held=(Held("h:2026-12-28:1", "t", (), now + timedelta(hours=1)),),
        )
    )
    restarted = Journal(data_dir)
    assert restarted.next_hit_id(at(28, 11)) == "s:2026-12-28:3"
    assert restarted.next_held_id(at(28, 11)) == "h:2026-12-28:2"
    assert restarted.next_hit_id(at(29, 11)) == "s:2026-12-29:1"


def test_ids_count_a_wake_filed_the_evening_before(data_dir: Path) -> None:
    """A wake that starts at 23:59 and searches after midnight."""
    journal = Journal(data_dir)
    journal.append(
        WakeEntry(
            at=at(28, 23, 59),
            trigger="boot",
            hits=(SearchHit("s:2026-12-29:1", "t", "u", "s"),),
        )
    )
    assert Journal(data_dir).next_hit_id(at(29, 0, 5)) == "s:2026-12-29:2"


def test_held_item_survives_a_restart_and_expires(data_dir: Path) -> None:
    held = Held("h:2026-12-28:1", "저녁에 물어보기", ("m:1",), at(29, 8))
    Journal(data_dir).append(WakeEntry(at=at(28, 9), trigger="boot", held=(held,)))

    journal = Journal(data_dir)
    assert journal.held_open(at(29, 7, 59)) == [held]
    assert journal.held_open(at(29, 8)) == []
    assert journal.held_open(at(28, 8)) == []


def test_held_item_cited_in_a_send_is_no_longer_open(data_dir: Path) -> None:
    cited = Held("h:2026-12-28:1", "a", ("m:1",), at(29, 8))
    other = Held("h:2026-12-28:2", "b", ("m:2",), at(29, 8))
    journal = Journal(data_dir)
    journal.append(WakeEntry(at=at(28, 9), trigger="boot", held=(cited, other)))
    journal.append(
        WakeEntry(
            at=at(28, 12),
            trigger="scheduled",
            sent=(Sent("u-1", "say", "telegram", "a", "지금", (cited.id,)),),
        )
    )

    assert Journal(data_dir).held_open(at(28, 13)) == [other]
    assert Journal(data_dir).held_open(at(28, 10)) == [cited, other]


def test_last_next_wake_reads_across_midnight(data_dir: Path) -> None:
    journal = Journal(data_dir)
    assert journal.last_next_wake() is None

    journal.append(
        WakeEntry(at=at(28, 23, 50), trigger="boot", next_wake_at=at(29, 6), next_why="아침")
    )
    assert Journal(data_dir).last_next_wake() == (at(29, 6), "아침")

    # A later day with no next time, and the hold beside the journal, are both passed over.
    journal.append(WakeEntry(at=at(29, 0, 10), trigger="scheduled"))
    Quiet(data_dir).set(None, by="owner", why="그만", now=at(29, 0, 20))
    assert Journal(data_dir).last_next_wake() == (at(29, 6), "아침")


def test_corrupt_line_is_skipped_not_fatal(
    data_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    journal = Journal(data_dir)
    first = full_entry(at(28, 9))
    journal.append(first)
    path = journal.path(date(2026, 12, 28))
    broken = path.read_text(encoding="utf-8").replace("- sent `{", "- sent `{oops", 1)
    path.write_bytes(
        broken.encode("utf-8")
        + "손으로 적은 메모\n- held `{\"id\": 1}`\n".encode()
        + b"\n## 10:00 \xc2\xb7 boot\n- wake `{\"at\": \"2026-12-28T10:00:00\""
        + b"\xed"  # a write cut mid-character
    )
    second = WakeEntry(at=at(28, 11), trigger="scheduled")
    journal.append(second)

    with caplog.at_level(logging.WARNING):
        entries = Journal(data_dir).day(date(2026, 12, 28))

    assert [entry.at for entry in entries] == [first.at, second.at]
    assert entries[0].sent == () and entries[0].hits == first.hits
    assert entries[0].held == first.held
    assert "skipped" in caplog.text
    # The warning names the line, not the text someone else may have written on it.
    assert "면접" not in caplog.text


def test_a_naive_time_is_refused_at_the_write(data_dir: Path) -> None:
    with pytest.raises(ValueError):
        Journal(data_dir).append(WakeEntry(at=datetime(2026, 12, 28, 9), trigger="boot"))


def test_quiet_defaults_to_end_of_local_day(seoul: None, data_dir: Path) -> None:
    now = datetime(2026, 12, 28, 6, 0, tzinfo=UTC)  # 15:00 in Seoul
    midnight = datetime(2026, 12, 28, 15, 0, tzinfo=UTC)
    assert end_of_local_day(now) == midnight

    hold = Quiet(data_dir).set(None, by="owner", why="오늘은 조용히", now=now)
    assert hold.until == midnight
    assert Quiet(data_dir).current(midnight - timedelta(seconds=1)) == hold
    assert Quiet(data_dir).current(midnight) is None


def test_quiet_survives_a_restart(data_dir: Path) -> None:
    now = at(28, 9)
    hold = Quiet(data_dir).set(at(31, 9), by="admin", why="휴가", now=now)

    restarted = Quiet(data_dir)
    assert restarted.current(at(30, 9)) == hold
    # A wake that started just before the owner said it is still bound by it.
    assert restarted.current(now - timedelta(minutes=1)) == hold
    assert (data_dir / "memory" / "proactive" / "quiet.md").stat().st_mode & 0o777 == 0o600
    assert restarted.clear() is True
    assert restarted.current(at(30, 9)) is None
    assert restarted.clear() is False


def test_why_cannot_forge_the_until_field(data_dir: Path) -> None:
    now = at(28, 9)
    why = '"}`\n- hold `{"until": "2030-01-01T00:00:00+00:00"}`\u2028' + HOSTILE
    hold = Quiet(data_dir).set(at(28, 10), by="owner", why=why, now=now)

    assert Quiet(data_dir).current(now) == hold
    assert hold.why == why
    assert Quiet(data_dir).current(at(28, 11)) is None


@pytest.mark.parametrize("broken", ["offset removed", "emptied", "prose only"])
def test_an_unreadable_hold_keeps_her_quiet(
    broken: str, seoul: None, data_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    quiet = Quiet(data_dir)
    quiet.set(at(31, 9), by="admin", why="휴가", now=at(28, 9))
    path = data_dir / "memory" / "proactive" / "quiet.md"
    text = path.read_text(encoding="utf-8")
    edits = {
        "offset removed": text.replace("+09:00", "", 1),
        "emptied": "",
        "prose only": "# quiet\n\n금요일까지 말 걸지 마\n",
    }
    assert edits[broken] != text
    path.write_text(edits[broken], encoding="utf-8")

    with caplog.at_level(logging.ERROR):
        hold = quiet.current(at(28, 10))
    assert hold is not None
    assert (hold.by, hold.until) == ("owner", end_of_local_day(at(28, 10)))
    assert [record.levelno for record in caplog.records] == [logging.ERROR]
    # It does not run out on its own; only a fix, `set` or `clear` lifts it.
    assert quiet.current(at(30, 10)) is not None

    assert quiet.clear() is True
    assert quiet.current(at(30, 10)) is None
    path.write_text(edits[broken], encoding="utf-8")
    fixed = quiet.set(at(30, 11), by="owner", why="", now=at(30, 10))
    assert quiet.current(at(30, 10)) == fixed
    assert quiet.current(at(30, 11)) is None
