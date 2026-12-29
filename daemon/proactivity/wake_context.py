"""What she is shown each time she wakes (docs/design/2026-12-30-proactivity-design.md 1).

Code assembles it, every wake, in one fixed order: now, what she herself did today,
what she has learned about when to talk, the owner, the day, what she already looked
up, and her later list. No model call and nothing is written.

Every read is bounded by `now`, because the replay harness steps the clock through
this code. Every string other people wrote - and her own earlier lines, which were
written with such strings in front of her - goes inside `wake_tools.fence`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from daemon import timesense
from daemon.companion import fact_line
from daemon.memory.base import RecalledItem
from daemon.memory.consolidation import PROFILE_FILE
from daemon.memory.entities import proactive_eligible
from daemon.memory.log import from_iso, local_date, utc_iso
from daemon.memory.store import Store
from daemon.proactivity import agenda, candidates, rails, topics
from daemon.proactivity.base import Reading
from daemon.proactivity.journal import Journal, Quiet, end_of_local_day
from daemon.proactivity.wake_tools import fence

CONTEXT_CHAR_BUDGET = 24_000
"""Over it, the oldest conversation lines go first. Facts and the day never go; the
other lists are bounded by the constants below so they cannot push either out."""

CONVERSATION_DAYS = 3
LINE_CHARS = 300
SENT_CHARS = 200
PROFILE_CHARS = 4000
MAX_FACTS = 500
MAX_HITS = 30
MAX_HELD = 20
MAX_ENTITIES = 40
SILENT_WHYS = 3
IGNORED_AFTER = timedelta(hours=6)
"""How long a message goes unanswered before it counts as ignored. Whatever settles
`outcome` should share this constant."""
_LAST_WROTE_DAYS = 30
_WEEKDAYS = "월화수목금토일"
_UNTRUSTED = "(untrusted source - not the user's own words)"
_PROFILE_ID_RE = re.compile(r"\[#(\d+)\]")


@dataclass(frozen=True, slots=True)
class WakeContext:
    text: str
    events: dict[str, agenda.Event]
    """`e:<n>` -> every event listed in the day block, to seed `WakeSession.events`."""


async def assemble(
    *,
    now: datetime,
    trigger: str,
    reading: Reading,
    store: Store,
    journal: Journal,
    quiet: Quiet,
    data_dir: Path,
    owner_names: Sequence[str],
    assistant_names: Sequence[str],
    bridge: topics.Bridge | None,
    calendar_email: str,
    proactive_rules: Sequence[str],
    nonce: str,
) -> WakeContext:
    facts, current_ids = _facts_block(now, store, nonce)
    before = [
        _now_block(now, trigger, reading, store, journal, quiet),
        _herself_block(now, store, journal, nonce),
        _rules_block(proactive_rules),
        facts,
        _profile_block(data_dir, current_ids, nonce),
    ]
    day, events = await _day_block(now, bridge, calendar_email, nonce)
    after = [
        _open_loops_block(now, store, nonce),
        _entities_block(now, store, owner_names, assistant_names, nonce),
        day,
        _looked_block(now, journal, nonce),
        _later_block(now, journal, nonce),
    ]
    # Two characters per joint, and one more joint for the conversation itself.
    taken = sum(len(block) + 2 for block in [*before, *after])
    talk = _conversation_block(now, store, nonce, CONTEXT_CHAR_BUDGET - taken)
    return WakeContext("\n\n".join([*before, talk, *after]), events)


def _one_line(value: object, limit: int) -> str:
    flat = " ".join(str(value).split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _local(moment: datetime) -> str:
    return f"{moment.astimezone():%Y-%m-%d %H:%M}"


# --- now ----------------------------------------------------------------------


def _now_block(
    now: datetime,
    trigger: str,
    reading: Reading,
    store: Store,
    journal: Journal,
    quiet: Quiet,
) -> str:
    lines = [
        "## 지금",
        timesense.now_block(now),
        f"- 깨어난 이유: {_one_line(trigger, LINE_CHARS)}",
        *_presence_lines(reading),
        _last_wrote_line(now, store),
        _quiet_line(now, quiet),
        f"- 오늘 보낸 메시지: {rails.messages_today(store, now)}/{rails.MAX_MESSAGES_PER_DAY}",
        f"- 오늘 깨어난 횟수: {rails.wakes_today(journal, now)}/{rails.MAX_WAKES_PER_DAY}",
    ]
    return "\n".join(lines)


def _presence_lines(reading: Reading) -> list[str]:
    def known(value: bool | None, yes: str, no: str) -> str:
        return "알 수 없음" if value is None else (yes if value else no)

    idle = reading.idle_seconds
    app = reading.foreground_app
    return [
        "- 마지막 키보드·마우스 입력: "
        + ("알 수 없음" if idle is None else f"{int(idle // 60)}분 전"),
        f"- 앞에 떠 있는 앱: {'알 수 없음' if app is None else _one_line(app, 80)}",
        f"- 마이크: {known(reading.mic_busy, '누가 쓰는 중', '비어 있음')}",
        f"- 스피커: {known(reading.output_busy, '소리가 나는 중', '비어 있음')}",
        f"- 음소거: {known(reading.output_muted, '음소거됨', '아님')}",
        f"- 화면 잠금: {known(reading.screen_locked, '잠김', '풀려 있음')}",
    ]


def _last_wrote_line(now: datetime, store: Store) -> str:
    for row in reversed(store.conversation_between(now - timedelta(days=_LAST_WROTE_DAYS), now)):
        if row["role"] == "user" and row["origin"] == "owner" and row["quality"] == "ok":
            minutes = int((now - from_iso(row["ts"])).total_seconds() // 60)
            return f"- 유저가 마지막으로 말한 지: {minutes}분"
    return f"- 유저가 마지막으로 말한 지: {_LAST_WROTE_DAYS}일 넘음"


def _quiet_line(now: datetime, quiet: Quiet) -> str:
    try:
        hold = quiet.current(now)
    except OSError:
        # Not "no hold": `say` and `offer` refuse on the same error.
        return (
            "- 조용히 하라는 지시: 파일을 읽지 못했다. 지시가 있는 것으로 취급한다 "
            "(say/offer는 보내지지 않는다)."
        )
    if hold is None:
        return "- 조용히 하라는 지시: 없음"
    why = f" - {_one_line(hold.why, LINE_CHARS)}" if hold.why else ""
    return (
        f"- 조용히 하라는 지시: {_local(hold.until)}까지 ({hold.by}){why}. "
        "그때까지 say/offer는 보내지지 않는다."
    )


# --- herself today ------------------------------------------------------------


def _herself_block(now: datetime, store: Store, journal: Journal, nonce: str) -> str:
    latest = utc_iso(now)
    sent = []
    for row in reversed(store.utterances_since(since=now - timedelta(hours=24))):
        if row["kind"] not in {"say", "offer"} or row["spoken_at"] > latest:
            continue
        spoken = from_iso(row["spoken_at"])
        sent.append(
            f"- {timesense.relative(spoken, now)} {row['route']} {row['kind']}: "
            f"{_one_line(row['text'], SENT_CHARS)} → {_landed(row, spoken, now)}"
        )
    today = now.astimezone().date()
    silent = [
        f"- {timesense.relative(entry.at, now)}: {_one_line(entry.quiet_why, SENT_CHARS)}"
        for day in (today - timedelta(days=1), today)
        for entry in journal.day(day)
        if entry.quiet_why and entry.at <= now
    ][-SILENT_WHYS:]
    body = [
        "보낸 것 (지난 24시간, → 뒤는 그 뒤에 일어난 일):",
        *(sent or ["(없다)"]),
        "최근에 말하지 않기로 한 이유:",
        *(silent or ["(없다)"]),
    ]
    return "## 오늘의 너\n" + fence(
        "네가 전에 보낸 말과 남긴 이유의 기록이다.", "\n".join(body), nonce
    )


def _landed(row, spoken: datetime, now: datetime) -> str:
    """What happened next, from the columns, as far as `now` had seen it.

    `stopped` is the exception: no column says when, so a replay over rows that
    already carry it shows it from the moment the message was sent.
    """
    landed = []
    if row["label"] and row["labeled_at"] is not None and row["labeled_at"] <= utc_iso(now):
        landed.append("👍" if row["label"] == "good" else "👎")
    latency = row["reply_latency_s"]
    if row["outcome"] == "replied" and latency is not None:
        if spoken + timedelta(seconds=latency) <= now:
            landed.append(f"{max(1, latency // 60)}분 뒤 답장")
    elif row["outcome"] == "ignored" and spoken + IGNORED_AFTER <= now:
        landed.append("무시됨")
    elif row["outcome"] == "stopped":
        landed.append("그만")
    return ", ".join(landed) or "아직"


# --- learned rules ------------------------------------------------------------


def _rules_block(rules: Sequence[str]) -> str:
    lines = [f"- {' '.join(rule.split())}" for rule in rules]
    return "\n".join(["## 먼저 말 걸 때 (배운 것)", *(lines or ["(아직 없다)"])])


# --- the owner ----------------------------------------------------------------


def _facts_block(now: datetime, store: Store, nonce: str) -> tuple[str, set[int]]:
    """The block, and the ids of the facts in it."""
    latest = utc_iso(now)
    known, relayed, ids = [], [], set()
    for row in store.active_entries(MAX_FACTS, today=local_date(now)):
        if row["created_at"] > latest:
            continue
        ids.add(row["id"])
        item = RecalledItem(
            content=row["body"],
            ts=from_iso(row["updated_at"]),
            role="memory",
            score=float(row["importance"]),
            reason="curated",
            origin=row["origin"],
            entry_id=row["id"],
            kind=row["kind"],
            last_confirmed_at=(
                None
                if row["last_confirmed_at"] is None
                else from_iso(row["last_confirmed_at"])
            ),
        )
        # The chat prompt's own line, so the age stamp cannot drift from it; only
        # the id is spelled as a ground is cited.
        line = fact_line(item, now).replace(f"[#{item.entry_id}]", f"[f:{item.entry_id}]", 1)
        (known if item.origin in {"owner", "agent"} else relayed).append(line)
    blocks = ["## 유저에 대해 아는 것", *(known or ([] if relayed else ["(없다)"]))]
    if relayed:
        blocks.append(
            fence("남이 쓴 글에서 온 사실이라 확실하지 않다.", "\n".join(relayed), nonce)
        )
    return "\n".join(blocks), ids


def _profile_block(data_dir: Path, current_ids: set[int], nonce: str) -> str:
    """`USER.md` is rewritten weekly, so a fact can have ended since: a line naming
    one that is not in the facts block is left out."""
    try:
        text = (data_dir / PROFILE_FILE).read_text(encoding="utf-8", errors="replace").strip()
    except FileNotFoundError:
        text = ""
    except OSError:
        text = "(읽지 못했다)"
    text = "\n".join(
        line
        for line in text.split("\n")
        if all(int(found) in current_ids for found in _PROFILE_ID_RE.findall(line))
    )
    if not text:
        return "## USER.md\n(없다)"
    # One vocabulary of ids: `[#12]` there is the fact she cites as `f:12`.
    text = _PROFILE_ID_RE.sub(r"[f:\1]", text)
    if len(text) > PROFILE_CHARS:
        text = text[:PROFILE_CHARS] + "\n(뒤는 잘렸다)"
    return "## USER.md\n" + fence("유저에 대해 정리해 둔 문서다.", text, nonce)


def _conversation_block(now: datetime, store: Store, nonce: str, room: int) -> str:
    """The newest lines that fit in `room` characters, in reading order."""
    lines = []
    for row in store.conversation_between(now - timedelta(days=CONVERSATION_DAYS), now):
        if row["quality"] != "ok":
            continue
        who = row["role"]
        if row["origin"] not in {"owner", "agent"}:
            who = f"{who} {_UNTRUSTED}"
        when = timesense.relative(from_iso(row["ts"]), now)
        lines.append(f"- [m:{row['id']}] {when} {who}: {_one_line(row['content'], LINE_CHARS)}")

    def block(kept: list[str]) -> str:
        cut = len(lines) - len(kept)
        note = [f"(더 오래된 {cut}줄은 뺐다)"] if cut else []
        return "## 최근 대화\n" + fence(
            f"지난 {CONVERSATION_DAYS}일의 대화 기록이다. 음성 받아쓰기는 틀릴 수 있다.",
            "\n".join([*note, *kept]) or "(없다)",
            nonce,
        )

    # What the block costs before any line, with the cut note at its longest.
    used = len(block([]))
    start = len(lines)
    while start and used + len(lines[start - 1]) + 1 <= room:
        start -= 1
        used += len(lines[start]) + 1
    return block(lines[start:])


def _open_loops_block(now: datetime, store: Store, nonce: str) -> str:
    """The open-loop detector as a list of unfinished threads, not as a trigger. Its
    reason is built from lexicon words and clock times, never from the message."""
    found = candidates.open_loop_candidates(store, now)
    rows = store.messages_by_ids([int(item.payload["message_id"]) for item in found])
    lines = [
        f"- [m:{message_id}] {item.reason}"
        for item in found
        if (message_id := int(item.payload["message_id"])) in rows
        and rows[message_id]["quality"] == "ok"
    ]
    if not lines:
        return "## 아직 결과를 못 들은 일\n(없다)"
    return "## 아직 결과를 못 들은 일\n" + fence(
        "대화에서 찾아낸, 그 뒤가 궁금한 일이다.", "\n".join(lines), nonce
    )


def _aliases(raw: str) -> list[str]:
    """The column is only checked to be JSON: anything but a list of names is none."""
    value = json.loads(raw)
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value
    return []


def _entities_block(
    now: datetime,
    store: Store,
    owner_names: Sequence[str],
    assistant_names: Sequence[str],
    nonce: str,
) -> str:
    latest = utc_iso(now)
    names = [
        f"- {_one_line(row['name'], 80)}" + (f" ({row['kind']})" if row["kind"] else "")
        for row in store.entities()
        if row["created_at"] <= latest
        and proactive_eligible(
            row["kind"],
            row["name"],
            owner_names=owner_names,
            assistant_names=assistant_names,
            aliases=_aliases(row["aliases"]),
        )
    ][:MAX_ENTITIES]
    if not names:
        return "## 유저의 주변\n(없다)"
    return "## 유저의 주변\n" + fence(
        "대화에서 뽑은 이름들이다. 많이 나온 순서다.", "\n".join(names), nonce
    )


# --- the day ------------------------------------------------------------------


async def _day_block(
    now: datetime, bridge: topics.Bridge | None, email: str, nonce: str
) -> tuple[str, dict[str, agenda.Event]]:
    """Events from `now` to the end of tomorrow. The ids are `e:1..`, the numbering
    `CalendarRead` continues from once these are in `WakeSession.events`."""
    title = "## 오늘과 내일 일정"
    if bridge is None or not email:
        return f"{title}\n캘린더를 읽지 않는다 (연결되어 있지 않다).", {}
    end = end_of_local_day(end_of_local_day(now))
    found = await agenda.fetch(bridge, email, now, end)
    if found.note:
        # The reason carries the server's own words, so it is fenced like a title.
        failed = fence("캘린더를 읽지 못했다. 아래는 그 이유다.", found.note, nonce)
        return f"{title}\n{failed}", {}
    events: dict[str, agenda.Event] = {}
    lines = []
    for number, event in enumerate(sorted(found.events, key=lambda e: e.starts_at), start=1):
        events[f"e:{number}"] = event
        local = event.starts_at.astimezone()
        day = f"{local:%Y-%m-%d} ({_WEEKDAYS[local.weekday()]}) {local:%H:%M}"
        lines.append(f"- [e:{number}] {day} {event.title}")
    if len(found.events) >= agenda.MAX_EVENTS:
        lines.append(
            f"(한 번에 {agenda.MAX_EVENTS}개까지만 보인다. 더 있을 수 있으니 필요하면 "
            "calendar_read로 읽어라.)"
        )
    body = fence(
        "유저의 캘린더에서 읽은 일정이다. 제목은 초대를 보낸 사람이 쓴 글일 수 있다.",
        "\n".join(lines) or "(일정이 없다)",
        nonce,
    )
    return f"{title}\n{body}", events


# --- already looked up, and the later list ------------------------------------


def _looked_block(now: datetime, journal: Journal, nonce: str) -> str:
    hits = list(journal.search_hits(now).values())
    lines = []
    for hit in hits[-MAX_HITS:]:
        parts = (_one_line(hit.snippet, topics.MAX_SNIPPET_CHARS), hit.url)
        tail = "".join(f" | {part}" for part in parts if part)
        lines.append(f"- [{hit.id}] {_one_line(hit.title, topics.MAX_TITLE_CHARS)}{tail}")
    if len(hits) > MAX_HITS:
        lines.insert(0, f"(더 오래된 결과 {len(hits) - MAX_HITS}개는 뺐다)")
    if not lines:
        return "## 이미 찾아본 것\n(없다)"
    return "## 이미 찾아본 것\n" + fence(
        "전에 웹에서 검색한 결과다. 남이 쓴 글이다.", "\n".join(lines), nonce
    )


def _later_block(now: datetime, journal: Journal, nonce: str) -> str:
    held = journal.held_open(now)
    lines = [
        f"- [{item.id}] {_one_line(item.text, LINE_CHARS)} "
        f"(근거 {', '.join(item.grounds)}; {_local(item.expires_at)}까지)"
        for item in held[-MAX_HELD:]
    ]
    if len(held) > MAX_HELD:
        lines.insert(0, f"(더 오래된 항목 {len(held) - MAX_HELD}개는 뺐다)")
    if not lines:
        return "## 나중에 말하려던 것\n(없다)"
    return "## 나중에 말하려던 것\n" + fence(
        "네가 전에 미뤄 둔 것이다.", "\n".join(lines), nonce
    )
