"""What she is shown each time she wakes (docs/design/2026-12-30-proactivity-design.md 1).

Code assembles it, every wake, in one fixed order: now, what she herself did today,
what she has learned about when to talk, what the owner told her to do from now on,
the owner, the day, what she already looked up, and her later list. No model call and
nothing is written.

Every read is bounded by `now`, because the replay harness steps the clock through
this code. Every string other people wrote - and her own earlier lines, which were
written with such strings in front of her - goes inside `wake_tools.fence`.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from daemon import timesense
from daemon.companion import (
    STANDING_INSTRUCTION_CHARS,
    as_launched,
    fact_line,
    instruction_line,
    within,
)
from daemon.memory.base import RecalledItem
from daemon.memory.consolidation import PROFILE_FILE
from daemon.memory.entities import proactive_eligible
from daemon.memory.log import from_iso, local_date, utc_iso
from daemon.memory.standing import StandingReader
from daemon.memory.store import Store, instruction_said
from daemon.proactivity import agenda, candidates, rails, topics
from daemon.proactivity.base import Reading
from daemon.proactivity.journal import Journal, Quiet, end_of_local_day
from daemon.proactivity.outcomes import IGNORED_AFTER
from daemon.proactivity.wake_tools import fence
from daemon.tools.web_search import MAX_QUERY_CHARS, MAX_SNIPPET_CHARS, MAX_TITLE_CHARS

logger = logging.getLogger(__name__)

CONTEXT_CHAR_BUDGET = 26_000
"""The whole context. Every block but the conversation has a cap of its own
(`BLOCK_CHARS`), and the conversation gets whatever the others did not use.

24,000 until the standing instructions got a block: its room was added here
rather than taken from the conversation's floor or another block's cap."""

CONVERSATION_FLOOR = 5_000
"""What the conversation is left when every other block is at its cap: about 16
lines at `LINE_CHARS`, some 50 of ordinary length. Picking a conversation back up
is one of the three things a wake is for, so no amount of searching, holding or
remembering may take this from it."""

BLOCK_CHARS = {
    "지금": 900,
    "오늘의 너": 2_000,
    "먼저 말 걸 때 (배운 것)": 1_400,
    # The chat prompt's ceiling for the same lines, and the heading on top of it:
    # the list a wake reads is the list a turn reads, cut at the same place.
    "상시 지시": STANDING_INSTRUCTION_CHARS + len("## 상시 지시\n"),
    "유저에 대해 아는 것": 3_000,
    "USER.md": 2_800,
    "아직 결과를 못 들은 일": 900,
    "유저의 주변": 900,
    "오늘과 내일 일정": 1_300,
    "이미 찾아본 것": 4_000,
    "나중에 말하려던 것": 1_400,
}
"""The most characters each block may take, heading and fence included. Together
with `CONVERSATION_FLOOR` and the joints they fit `CONTEXT_CHAR_BUDGET`.

Sized from what each holds on the owner's data (2026-12-30: 15 facts in about
1,100 characters, a 2,400-character `USER.md`, 18 names) with room to grow, and
from what it is for. The search block is the largest because it is what stops a
second search of the same topic, and it is the one that overran before: 30 results
at up to 390 characters each. `지금` and the day are not lists - every line in them
is bounded where it is built - so their caps are a ceiling a test holds them to.
A block over its cap drops whole lines from its far end and says how many."""

CONVERSATION_DAYS = 3
LINE_CHARS = 300
SENT_CHARS = 200
NAME_CHARS = 80
MAX_FACTS = 500
MAX_QUERIES = 12
"""Of today's search queries, the newest this many. A wake may search three times."""
SILENT_WHYS = 3
_LAST_WROTE_DAYS = 30
_WEEKDAYS = "월화수목금토일"
_UNTRUSTED = "(untrusted source - not the user's own words)"
_PROACTIVE = "네가 먼저 보낸 말 (proactive)"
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
    rules, shown_rules = _rules_block(proactive_rules)
    before = [
        _now_block(now, trigger, reading, store, journal, quiet),
        _herself_block(now, store, journal, nonce),
        rules,
        _instructions_block(now, store),
        facts,
        _profile_block(data_dir, current_ids, nonce),
    ]
    day, events = await _day_block(now, bridge, calendar_email, nonce)
    after = [
        _open_loops_block(now, store, nonce),
        _entities_block(now, store, owner_names, assistant_names, shown_rules, nonce),
        day,
        _looked_block(now, journal, nonce),
        _later_block(now, journal, nonce),
    ]
    # Two characters per joint, and one more joint for the conversation itself.
    taken = sum(len(block) + 2 for block in [*before, *after])
    talk = _conversation_block(
        now, store, nonce, max(CONVERSATION_FLOOR, CONTEXT_CHAR_BUDGET - taken)
    )
    return WakeContext("\n\n".join([*before, talk, *after]), events)


def _one_line(value: object, limit: int) -> str:
    flat = " ".join(str(value).split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _capped(
    lines: Sequence[str],
    cap: int,
    render: Callable[[Sequence[str], int], str],
    *,
    keep_last: bool = True,
) -> str:
    """`render(kept, cut)` over as many of `lines` as keep it within `cap`.

    Lines are dropped whole from the far end - the oldest when `keep_last`, else the
    last - and `render` is told how many, so the block can say so.
    """

    def block(count: int) -> str:
        kept = lines[len(lines) - count :] if keep_last else lines[:count]
        return render(kept, len(lines) - count)

    whole = block(len(lines))
    if len(whole) <= cap:
        return whole
    # What the block costs before any line, with the cut note at its longest.
    used = len(render([], len(lines)))
    count = 0
    for line in reversed(lines) if keep_last else lines:
        if used + len(line) + 1 > cap:
            break
        used += len(line) + 1
        count += 1
    # The count above is exact unless the fence rewrote a marker inside a line.
    while count and len(block(count)) > cap:
        count -= 1
    return block(count)


def _cut(count: int, what: str) -> list[str]:
    return [f"({what} {count}개는 뺐다)"] if count else []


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
        f"- 깨어난 이유: {_one_line(trigger, NAME_CHARS)}",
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
        f"- 앞에 떠 있는 앱: {'알 수 없음' if app is None else _one_line(app, NAME_CHARS)}",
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
    why = f" - {_one_line(hold.why, SENT_CHARS)}" if hold.why else ""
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

    def render(kept: Sequence[str], cut: int) -> str:
        body = [
            "보낸 것 (지난 24시간, → 뒤는 그 뒤에 일어난 일):",
            *_cut(cut, "더 오래된"),
            *(kept or ([] if cut else ["(없다)"])),
            "최근에 말하지 않기로 한 이유:",
            *(silent or ["(없다)"]),
        ]
        return "## 오늘의 너\n" + fence(
            "네가 전에 보낸 말과 남긴 이유의 기록이다.", "\n".join(body), nonce
        )

    return _capped(sent, BLOCK_CHARS["오늘의 너"], render)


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


def _rules_block(rules: Sequence[str]) -> tuple[str, Sequence[str]]:
    """The block, and the rules it shows: one the cap cut is not in force here."""
    title = "먼저 말 걸 때 (배운 것)"
    lines = [f"- {_one_line(rule, LINE_CHARS)}" for rule in rules]
    shown = len(lines)

    def render(kept: Sequence[str], cut: int) -> str:
        nonlocal shown
        shown = len(kept)
        body = [*_cut(cut, "더 오래된"), *kept]
        return "\n".join([f"## {title}", *(body or ["(아직 없다)"])])

    # `_capped` returns its last `render`, so `shown` is what the block holds.
    text = _capped(lines, BLOCK_CHARS[title], render)
    return text, rules[len(rules) - shown :]


# --- standing instructions ----------------------------------------------------


def _instructions_block(now: datetime, store: Store) -> str:
    """What the owner asked for "from now on", said last first: the lines the chat
    prompt shows, cut where it cuts them (`daemon/companion.py`, `instruction_line`
    and `within`), so she speaks first the way she answers.

    Not fenced, like the learned rules above it and unlike the facts below: these
    are the owner's own instructions (docs/adr/0028) and are to be followed. The id
    stays `[#N]` - it is not a ground a message can cite, as `[f:N]` is. A row
    whose origin is `untrusted` is left out and logged, as the chat prompt's read
    does (`daemon/memory/standing.py`); a rebuilt one, `system`, stays.

    Read through `active_entries` with this wake's date, not through the store's
    dedicated read, which filters by the clock's: the replay harness steps `now`
    through this code. That read is ordered for facts, so the order is made here.
    """
    latest = utc_iso(now)
    rows = sorted(
        (
            row
            for row in store.active_entries(
                MAX_FACTS, today=local_date(now), kinds="instructions"
            )
            if row["created_at"] <= latest
        ),
        # When the owner said it, or last said it again, never `updated_at`, which a
        # restore or a promote moves (docs/adr/0028, corrections of 2027-01-01, R4).
        key=lambda row: (instruction_said(row), row["id"]),
        reverse=True,
    )
    try:
        # With the call each is followed with, as the chat prompt and the voice
        # opening show it (review round 1); a read that fails costs the arrows only.
        calls = {
            entry_id: as_launched(tool, arguments)
            for entry_id, (tool, arguments) in StandingReader(store).bound_actions().items()
        }
    except Exception:
        logger.exception("wake: the calls instructions are bound to could not be read")
        calls = {}
    lines = []
    ids = []
    for row in rows:
        if row["origin"] == "untrusted":
            logger.warning(
                "wake: instruction %s has an untrusted origin and is not shown", row["id"]
            )
            continue
        lines.append(instruction_line(row["id"], row["body"], calls.get(int(row["id"]))))
        ids.append(int(row["id"]))
    body = within(lines, STANDING_INSTRUCTION_CHARS, ids=ids)
    return "\n".join(["## 상시 지시", *(body or ["(없다)"])])


# --- the owner ----------------------------------------------------------------


def _facts_block(now: datetime, store: Store, nonce: str) -> tuple[str, set[int]]:
    """The block, and the ids of the facts in it."""
    latest = utc_iso(now)
    title = "유저에 대해 아는 것"
    lines, relayed, ids = [], set(), set()
    for row in store.active_entries(MAX_FACTS, today=local_date(now)):
        # Not to be brought up (docs/adr/0028). Out of `ids` too, which drops its
        # line from `USER.md`.
        if row["created_at"] > latest or row["no_mention"]:
            continue
        ids.add(row["id"])
        item = RecalledItem(
            content=_one_line(row["body"], LINE_CHARS),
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
        lines.append(line)
        if item.origin not in {"owner", "agent"}:
            relayed.add(line)

    def render(kept: Sequence[str], cut: int) -> str:
        known = [line for line in kept if line not in relayed]
        other = [line for line in kept if line in relayed]
        blocks = [f"## {title}", *(known or ([] if other or cut else ["(없다)"]))]
        if other:
            blocks.append(
                fence("남이 쓴 글에서 온 사실이라 확실하지 않다.", "\n".join(other), nonce)
            )
        return "\n".join([*blocks, *_cut(cut, "덜 중요한")])

    # Most important first, so the ones dropped are the least. A fact left out here
    # is still a fact: `ids` keeps it, and `recall` finds it.
    return _capped(lines, BLOCK_CHARS[title], render, keep_last=False), ids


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

    def render(kept: Sequence[str], cut: int) -> str:
        note = [f"(뒤의 {cut}줄은 뺐다)"] if cut else []
        return "## USER.md\n" + fence(
            "유저에 대해 정리해 둔 문서다.", "\n".join([*kept, *note]), nonce
        )

    return _capped(text.split("\n"), BLOCK_CHARS["USER.md"], render, keep_last=False)


def _conversation_block(now: datetime, store: Store, nonce: str, room: int) -> str:
    """The newest lines that fit in `room` characters, in reading order.

    Her own proactive lines are among them, marked as hers: the owner's reply to one
    is otherwise an answer with no question, and she matches it to the wrong message.
    They carry no `m:` id, because her own line is not something she may cite
    (`grounds._ok_message`).
    """
    lines = []
    rows = store.conversation_between(
        now - timedelta(days=CONVERSATION_DAYS), now, proactive=True
    )
    for row in rows:
        if row["quality"] != "ok":
            continue
        when = timesense.relative(from_iso(row["ts"]), now)
        said = _one_line(row["content"], LINE_CHARS)
        if row["session_kind"] == "proactive":
            lines.append(f"- {when} {_PROACTIVE}: {said}")
            continue
        who = row["role"]
        if row["origin"] not in {"owner", "agent"}:
            who = f"{who} {_UNTRUSTED}"
        lines.append(f"- [m:{row['id']}] {when} {who}: {said}")

    def render(kept: Sequence[str], cut: int) -> str:
        note = [f"(더 오래된 {cut}줄은 뺐다)"] if cut else []
        return "## 최근 대화\n" + fence(
            f"지난 {CONVERSATION_DAYS}일의 대화 기록이다. 음성 받아쓰기는 틀릴 수 있다.",
            "\n".join([*note, *kept]) or "(없다)",
            nonce,
        )

    return _capped(lines, room, render)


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
    title = "아직 결과를 못 들은 일"
    if not lines:
        return f"## {title}\n(없다)"

    def render(kept: Sequence[str], cut: int) -> str:
        return f"## {title}\n" + fence(
            "대화에서 찾아낸, 그 뒤가 궁금한 일이다.",
            "\n".join([*_cut(cut, "더 오래된"), *kept]),
            nonce,
        )

    return _capped(lines, BLOCK_CHARS[title], render)


def _aliases(raw: str) -> list[str]:
    """The column is only checked to be JSON: anything but a list of names is none."""
    value = json.loads(raw)
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value
    return []


_DROPPED = re.compile(r"(?P<subject>.+?)\s*얘기는 먼저 꺼내지 않는다\.?")
"""The one shape of rule that drops a subject, and the shape `proactive_preference`
is asked to write it in. Any other rule that names something ("MuseTalk 작업 중엔 말
걸지 않는다") is about when, not about what."""

_LETTER = "a-z0-9가-힣"
_JOINED = "와|과|이랑|랑|하고|이나|나"


def _fold(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def _named_in(names: Sequence[str], rules: Sequence[str]) -> bool:
    """Whether one of `rules` drops a subject that is one of `names`.

    Folded like `entities._bare_name`, and whole: no letter before the name ("버드"
    is not in "샌드버드"), and after it only the end, a non-letter or a joining
    particle ("카카오" is not in "카카오톡", "Sendbird와 UJET" names both). A
    one-character name matches nothing.
    """
    subjects = [
        match["subject"] for rule in rules if (match := _DROPPED.fullmatch(_fold(rule)))
    ]
    for name in names:
        bare = _fold(name)
        if len(bare) < 2:
            continue
        found = re.compile(
            rf"(?<![{_LETTER}]){re.escape(bare)}(?:{_JOINED})?(?![{_LETTER}])"
        )
        if any(found.search(subject) for subject in subjects):
            return True
    return False


def _owner_rules(now: datetime, store: Store, rules: Sequence[str]) -> list[str]:
    """Of `rules`, the ones the owner said. Who said a rule is a column of the
    mirror and never a bullet, so the file's text is matched to its row."""
    latest = utc_iso(now)
    said = {
        _fold(row["body"])
        for row in store.active_persona_rules("proactive")
        if row["origin"] == "owner" and row["created_at"] <= latest
    }
    return [rule for rule in rules if _fold(rule) in said]


def _entities_block(
    now: datetime,
    store: Store,
    owner_names: Sequence[str],
    assistant_names: Sequence[str],
    rules: Sequence[str],
    nonce: str,
) -> str:
    """The names around the owner, as things she might look into.

    A name the owner has dropped is left out: one named by an owner's rule of the
    `_DROPPED` shape, among the `## 먼저 말 걸 때` rules she is shown. That is where
    the owner's word about a subject lands (`proactive_preference`), and nothing
    else records it - an entity has a kind and no state. The rule itself is in her
    context and says what the owner said; this list is only an offer of topics, and
    it must not offer one the owner has ruled on.
    """
    latest = utc_iso(now)
    rules = _owner_rules(now, store, rules)
    title = "유저의 주변"
    names = [
        f"- {_one_line(row['name'], NAME_CHARS)}" + (f" ({row['kind']})" if row["kind"] else "")
        for row in store.entities()
        if row["created_at"] <= latest
        and proactive_eligible(
            row["kind"],
            row["name"],
            owner_names=owner_names,
            assistant_names=assistant_names,
            aliases=(aliases := _aliases(row["aliases"])),
        )
        and not _named_in((row["name"], *aliases), rules)
    ]
    if not names:
        return f"## {title}\n(없다)"

    def render(kept: Sequence[str], cut: int) -> str:
        return f"## {title}\n" + fence(
            "대화에서 뽑은 이름들이다. 많이 나온 순서다.",
            "\n".join([*kept, *_cut(cut, "덜 나온")]),
            nonce,
        )

    return _capped(names, BLOCK_CHARS[title], render, keep_last=False)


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


_SEARCHED = "web_search: "
"""How `wake_tools.WebSearch` writes a query into a wake's `looked` lines."""


def _queries(now: datetime, journal: Journal) -> list[str]:
    """What she searched for today, oldest first, with the local time of the wake.

    Without these she sees results and not what she asked, and asks again. A search
    that found nothing is here too: it was still run.
    """
    return [
        f"- {entry.at.astimezone():%H:%M} {_one_line(what[len(_SEARCHED) :], MAX_QUERY_CHARS)}"
        for entry in journal.day(now.astimezone().date())
        if entry.at <= now
        for what in entry.looked
        if what.startswith(_SEARCHED)
    ]


def _looked_block(now: datetime, journal: Journal, nonce: str) -> str:
    title = "이미 찾아본 것"
    queries = _queries(now, journal)
    older = len(queries) - MAX_QUERIES
    asked = [*_cut(max(older, 0), "더 오래된 검색"), *queries[-MAX_QUERIES:]]
    hits = []
    for hit in journal.search_hits(now).values():
        parts = (_one_line(hit.snippet, MAX_SNIPPET_CHARS), hit.url)
        tail = "".join(f" | {part}" for part in parts if part)
        hits.append(f"- [{hit.id}] {_one_line(hit.title, MAX_TITLE_CHARS)}{tail}")
    if not (asked or hits):
        return f"## {title}\n(없다)"

    def render(kept: Sequence[str], cut: int) -> str:
        body = [
            "오늘 검색한 말 (시각, 검색어):",
            *(asked or ["(없다)"]),
            "결과 (지난 48시간):",
            *_cut(cut, "더 오래된 결과"),
            *(kept or ([] if cut else ["(없다)"])),
        ]
        # The queries are hers, but she wrote them with other people's text in
        # front of her, so they sit inside the fence with the results.
        return f"## {title}\n" + fence(
            "전에 웹에서 검색한 말과 그 결과다. 검색어는 네가 썼고, 결과는 남이 쓴 글이다.",
            "\n".join(body),
            nonce,
        )

    return _capped(hits, BLOCK_CHARS[title], render)


def _later_block(now: datetime, journal: Journal, nonce: str) -> str:
    title = "나중에 말하려던 것"
    lines = [
        f"- [{item.id}] {_one_line(item.text, LINE_CHARS)} "
        f"(근거 {', '.join(item.grounds)}; {_local(item.expires_at)}까지)"
        for item in journal.held_open(now)
    ]
    if not lines:
        return f"## {title}\n(없다)"

    def render(kept: Sequence[str], cut: int) -> str:
        return f"## {title}\n" + fence(
            "네가 전에 미뤄 둔 것이다.",
            "\n".join([*_cut(cut, "더 오래된 항목"), *kept]),
            nonce,
        )

    return _capped(lines, BLOCK_CHARS[title], render)
