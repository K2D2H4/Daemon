"""The door: is this row the owner talking to the daemon?

docs/design/2026-12-29-memory-foundation-design.md section 1, ADR 0022. Until this
module every voice transcript was `origin='owner'` evidence, on the reasoning that
a microphone has no relay path. That reasoning is about *who could have typed it*
and says nothing about *who was in the room*: on the real log the daemon sat
through a client demo, a kick-off and an investor update, transcribed all three as
the owner's words, and reflection then curated a meeting it was never in. The same
log holds 126 voice rows with no Hangul in them - Korean, or a television, heard
as Hindi, Spanish, German and Thai.

So every message carries a label, `messages.quality`:

| | | set |
|---|---|---|
| `ok` | the default; evidence | - |
| `noise` | a transcript that is not words anyone said | per utterance, as it is recorded |
| `ambient` | a conversation the daemon overheard | per session, when the session ends |

**What a label does, and all it does:** a non-`ok` row is left out of reflection's
input (`Store.messages_for_day`), of recall (`Store.search_fts`, `recall._score`)
and of the proactive `association` query. It is never deleted, never edited, and
stays in the markdown log exactly as it was heard (non-negotiable 1). The admin
shows it greyed with its reason, and the owner can flip it; an owner's ruling is
sticky and the classifier never overrides it.

**Zero model calls.** `classify_utterance` runs inside `Companion.record` on the
voice path, and the rules have to be ones a person can read in the admin and
disagree with. A model that decided what the owner "really" said would be a second
transcriber with no log.

**Labels survive a rebuild through a sidecar**, `memory/quality.jsonl`. They have
to: `reindex` restores every row as `interactive`/`text`, so a rebuilt mirror
cannot tell a voice row from a typed one and the classifier cannot be re-run - and
an owner's flip is something the owner did. The sidecar is written by code, keyed
by `(log_file, ts, sha1(content))`, and is the markdown-side original: **sidecar
first, then the row**, the same order as the log and for the same reason. The log
format itself is unchanged and the label never enters prose a model reads
(non-negotiable 3).

## The thresholds, and what they were tuned on

Measured on the owner's log, 2026-08-06 to 2026-12-29: 756 voice `user` rows in
116 sessions (rows cut into sessions wherever 120 s pass in silence).

*Noise.* 126 rows hold no Hangul. 39 are labelled `noise` - 17 in another
script, 22 scraps with no word in them - one sits in an overheard session and is
`ambient`, and 86 are kept. Two rows that do hold Hangul are a bare "음.".
"Give me a lap." is among the kept, although it is almost certainly a mis-hearing:
this owner practises English interviews with the daemon, a short English sentence
is exactly what that sounds like, and nothing in the text tells the two apart. So
anything written in Latin letters that could be English is kept, and what is left
is what could not be anyone talking to the daemon in a language it is spoken to in:
another script entirely (Hindi, Thai, kana, Cyrillic), an accented scrap with no
plain word beside it ("ça", "¿Ah?"), or a scrap with no word in it ("la", "un",
"{UNINTELLIGIBLE}", a bare
"음."). English that is in fact garbage is left for verification-before-storage to
refuse as evidence; the door errs toward keeping.

*Ambient.* Three conditions, all required, because each one alone is somebody's
ordinary conversation:

  1. nobody addresses the daemon - no called wake word, no 반말 second person;
  2. the speech is polite-register (`-요`, `-니다`, `-죠`) in at least
     `MEETING_POLITE_SHARE` of the user turns. Sessions where the daemon was never
     addressed split cleanly here: of those with eight turns or more, the six
     overheard ones sit at 0.40-1.00 and the owner's own thirteen at 0.00-0.17;
  3. it is *shaped* like a meeting - long turns, or a run of turns nobody answered.
     This is what keeps an owner who simply speaks 존댓말 to their assistant from
     having every session set aside.

One session the three conditions miss by construction is caught by a fourth rule:
the wake word as a word of its own in the *middle* of a politely spoken first
transcript ("...해가지고 연락 드렸어요", `연락` being a wake alias), in a session that
goes on politely. Nobody called; the gate fired on a sentence said to someone else.
Every part of that is load-bearing, because `연락` is also just a word:

  * "The first transcript does not contain the wake word" sounds like the same
    test and is true of 106 of the 113 sessions - the gate consumes the name, and
    what the model transcribes first is the question that followed it.
  * The alias inside a longer word is not the alias: "연락처에 저장해 줘",
    "연락해야 하는 거 알려줘".
  * The alias as a whole word is still not enough: "오늘 엄마한테 연락 왔었어?" is
    the owner asking the daemon a question. What separates it from 11-27 is who
    is being spoken to, and the only trace of that in the text is register.

Result on that log: five sessions set aside (09-07, 09-09, 11-27, 11-30, 12-08),
140 rows with the daemon's replies; every one read by hand, none of them the owner
talking to the daemon.

Known miss, stated rather than hidden: a ten-turn overheard session of short polite
turns (09-30) has neither a meeting's shape nor a mid-sentence wake word, and
stays `ok`. Catching it means trusting register alone, which is condition 3's
whole reason for existing.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import re
import unicodedata
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from daemon.fs import open_private_append, secure_dir
from daemon.memory.log import from_iso

if TYPE_CHECKING:
    import sqlite3

    from daemon.memory.store import Store

logger = logging.getLogger(__name__)

Quality = Literal["ok", "ambient", "noise"]
LabelledBy = Literal["classifier", "owner"]

QUALITIES: tuple[Quality, ...] = ("ok", "ambient", "noise")
"""The exact vocabulary of `messages.quality`'s CHECK constraint."""

SIDECAR_PATH = Path("memory") / "quality.jsonl"

OWNER_REASON = "owner"
"""`quality_reason` for a label the owner set by hand. The reasons are short
machine strings; this one says there is no rule to read, only a person."""

# --- one utterance -----------------------------------------------------------

_HANGUL = re.compile(r"[\u1100-\u11FF\u3130-\u318F\uAC00-\uD7A3]")
"""Syllables and both jamo blocks. Jamo count because the door errs toward
keeping: a transcript of "ㅇㅇ" is odd, and it is still Korean."""

_CODE = re.compile(
    r"(?=.*[0-9])(?=.*[0-9].*[0-9]|.*[A-Za-z])[A-Za-z0-9]+(?:[\-.:/][A-Za-z0-9]+)*"
)
"""A token with two digits or more, or letters and a digit: "4417", "M4", "K2D2H4".
Not a lone digit - "1", "5." - which is what the transcriber writes for a cough."""
_DIGIT_RUN = re.compile(r"[0-9]{2,}")
_SYLLABLE = re.compile(r"[\uAC00-\uD7A3]")
_WORD = re.compile(r"[0-9A-Za-z\u3130-\u318F\uAC00-\uD7A3]+")
_LATIN_WORD = re.compile(r"[A-Za-z]+")
_LETTERS = re.compile(r"[^\W\d_]+")
"""Whole words in any script, so `café` is one accented word and not `caf`."""

_FOREIGN_MARKS = "¿¡"
"""Punctuation that only another language uses: "¿Ah?" has no accented letter in
it and is still not English."""

_TRANSCRIBER_MARK = re.compile(r"\{[^{}]*\}|<[^<>]*>")
"""`{UNINTELLIGIBLE}`, `<noise>`: the transcriber saying it heard nothing, in
letters. Not words anyone said."""

ENGLISH_MIN_WORD_LETTERS = 3
"""A Latin-letter utterance with a word this long could be English, and is kept.
Below it, only the handful of English words that really are that short count."""

_SHORT_ENGLISH = frozenset(
    """i ok no hi oh go so ah yo me my we he it is am do up on in at to of or if
    ai tv pr hr pc ui ux qa os id ip db vp pm""".split()
)
"""English words of one or two letters. What this exists to tell apart is "OK."
and "No, no." - things the owner says - from "la", "un", "da", "Za", "de la": a
Korean syllable the transcriber spelled out in Latin letters. The second line is
two-letter content words: "AI?", "TV", "PR" are whole questions in this owner's
working day."""

_FILLERS = frozenset({"음", "음음", "흠", "으음", "흐음", "엄", "으", "에"})
"""Hesitation sounds, and nothing that can be an answer. `응`, `네`, `어`, `아니`
are absent on purpose: "내일 병원 가?" - "응." is the only user row that exchange
has, and labelling it would take the evidence with it."""


def classify_utterance(text: str) -> tuple[Quality, str | None]:
    """Label one voice transcript. `("ok", None)` unless there is a reason.

    Only ever called for a voice `user` row: typed text is what the owner typed,
    whatever language it is in.
    """
    if _HANGUL.search(text):
        words = _WORD.findall(text)
        if words and all(word in _FILLERS for word in words):
            return "noise", "too_short"
        return "ok", None
    foreign = [char for char in text if not char.isascii() and char.isalpha()]
    if any(not unicodedata.name(char, "").startswith("LATIN") for char in foreign):
        # Another script: Devanagari, kana, Thai, Cyrillic. Not Korean and not
        # English, which are the two languages anyone speaks to this daemon in.
        return "noise", "no_hangul"
    if foreign or any(mark in text for mark in _FOREIGN_MARKS):
        # Latin with an accent is not automatically another language - "I love
        # that café.", "Let me send my résumé." - so it is noise only when no
        # plain word stands beside the accented one: "ça", "¿Ah?".
        if any(
            word.isascii() and len(word) >= ENGLISH_MIN_WORD_LETTERS
            for word in _LETTERS.findall(text)
        ):
            return "ok", None
        return "noise", "no_hangul"
    if _could_be_english(text) or _is_number_or_code(text):
        return "ok", None
    return "noise", "too_short"


def _is_number_or_code(text: str) -> bool:
    """The whole utterance is a number or a code: "4417" after "번호가 몇
    번이에요?", "010-1234-5678", a port, "K2D2H4", "M4".

    Labelled `too_short` it was no evidence, and the memory it was the whole
    value of was withdrawn (docs/adr/0028, Corrections R7). One token holding a
    digit, or several that are each a run of digits ("010 1234 5678"). Not
    scraps that merely have a digit among them: "2 3 4" and "k x ^ 6Y" are what
    the transcriber writes for a noise, and stay noise.
    """
    tokens = [token.strip(".,!?~") for token in text.split()]
    tokens = [token for token in tokens if token]
    if len(tokens) == 1:
        return _CODE.fullmatch(tokens[0]) is not None
    return len(tokens) > 1 and all(_DIGIT_RUN.fullmatch(token) for token in tokens)


def _could_be_english(text: str) -> bool:
    """Generous on purpose - see the module docstring. A word of three letters or
    more, or one of the few real English words shorter than that."""
    words = [word.lower() for word in _LATIN_WORD.findall(_TRANSCRIBER_MARK.sub(" ", text))]
    return any(
        len(word) >= ENGLISH_MIN_WORD_LETTERS or word in _SHORT_ENGLISH for word in words
    )


# --- one session -------------------------------------------------------------

MEETING_MIN_TURNS = 8
"""User turns before a session can be called a meeting at all. Under this there
is not enough to tell a conversation from the start of one."""

MEETING_POLITE_SHARE = 0.35
"""Between the owner's own never-addressed sessions (at most 0.17) and the
overheard ones (at least 0.40). See the module docstring."""

MEETING_LONG_TURN_SYLLABLES = 30
MEETING_LONG_SHARE = 0.25
"""A quarter of the turns running past thirty syllables: people explaining
something to each other. Not a separator on its own - one of the owner's own
sessions reaches 0.25 - which is why it is the third condition and not the first."""

MEETING_UNANSWERED_RUN = 6
"""User turns in a row with no reply between them: several people talking, and a
model that was not being asked anything. The owner's sessions peak at 5."""

WAKE_MISMATCH_MIN_TURNS = 2
"""User turns before `wake_mismatch` can fire. See
`_wake_fired_on_someone_elses_sentence`."""

WAKE_MID_SENTENCE_INDEX = 2
"""How many words must precede the wake word before it stops being a call. "야
벨라 뭐 해" calls; "...까 해가지고 연락 드렸어요" does not."""

_YOU = re.compile(
    r"(?<![\uAC00-\uD7A3])"
    r"(?:너|넌|널|너는|너도|너랑|너를|너만|너야|너한테|너의|너네|너가|네가|니가)"
    r"(?![\uAC00-\uD7A3])"
)
"""반말 second person. Nobody says `너` across a meeting table, and the owner says
it to the daemon constantly. Whole word: `너무` is not an address, and bare `네`
is "yes"."""

_POLITE = re.compile(r"(?:(?<![필중주개])요|니다|니까|죠)(?=[\s.?!,~]|$)")
"""A clause that ends politely. The lookbehind is for nouns that merely end in
`요` (필요, 중요, 주요, 개요)."""

_VOCATIVE = ("", "야", "아")


def classify_session(
    turns: Sequence[tuple[int, str, str]],
    *,
    wake_aliases: Sequence[str] = (),
    acted: bool = False,
) -> dict[int, tuple[Quality, str]]:
    """Rows of one voice session to relabel `ambient`, or `{}`.

    `acted`: something was done on the owner's request in this session - there
    is an action record of it. Then it was a conversation with the daemon,
    whatever its sentences look like, and nothing is relabelled: "그리고 이것도
    벨라 기억해 줄래요?" is polite, has the name mid-sentence, and is the owner
    asking for a memory. Set aside as `wake_mismatch`, the save made in it was
    withdrawn for having no owner words behind it (docs/adr/0028, Corrections R7).

    `turns` is `(message_id, role, content)` in order. A session is one thing: it
    was either a conversation with the daemon or one the daemon overheard, so the
    answer is every row or none - the daemon's replies included, because a reply
    to a meeting restates the meeting and would otherwise be recalled as memory.

    `wake_aliases` is what the wake gate matches on (`DAEMON_WAKE_ALIASES`).
    Without it nothing can be recognised as calling the daemon by name, and the
    `wake_mismatch` rule is off.
    """
    users = [content for _, role, content in turns if role == "user"]
    if not users or acted:
        return {}
    aliases = tuple(alias for alias in (a.strip() for a in wake_aliases) if alias)
    if any(_addresses_daemon(text, aliases) for text in users):
        return {}
    if _wake_fired_on_someone_elses_sentence(users, aliases):
        reason = "wake_mismatch"
    elif _looks_like_a_meeting(turns, users):
        reason = "meeting_session"
    else:
        return {}
    return {message_id: ("ambient", reason) for message_id, _, _ in turns}


def _addresses_daemon(text: str, aliases: Sequence[str]) -> bool:
    if _YOU.search(text):
        return True
    words = _WORD.findall(text)
    if not words:
        return False
    # A name is called at the head of a sentence ("벨라, ...", "야 벨라 ...") or
    # tacked on its end ("... 알려 줄래? 벨라"). Anywhere else it is a word in
    # somebody's sentence, which is the false trigger `wake_mismatch` names.
    called = {words[0], words[-1], *words[1:WAKE_MID_SENTENCE_INDEX]}
    return any(alias + suffix in called for alias in aliases for suffix in _VOCATIVE)


def _wake_fired_on_someone_elses_sentence(users: Sequence[str], aliases: Sequence[str]) -> bool:
    """The `wake_mismatch` rule. Four things, all of them:

      * the alias stands as a word of its own, two or more words into the first
        transcript - `연락처` and `연락해야` are other words;
      * that transcript is politely spoken - "연락 드렸어요" is said to a person,
        "연락 왔었어?" is asked of the daemon;
      * and the session as a whole is polite speech, by the same share a meeting
        needs, so one polite sentence does not set a conversation aside;
      * and there *is* a session: a lone "오늘 엄마한테 연락 왔었어요?" is all three
        of the above and is an owner who speaks 존댓말 asking a question. One
        sentence cannot show who it was said to; a second one can.

    The caller has already established that nobody addressed the daemon.
    """
    if len(users) < WAKE_MISMATCH_MIN_TURNS:
        return False
    first = users[0]
    words = _WORD.findall(first)
    if not any(word in aliases for word in words[WAKE_MID_SENTENCE_INDEX:]):
        return False
    if not _POLITE.search(first):
        return False
    polite = sum(1 for text in users if _POLITE.search(text))
    return polite / len(users) >= MEETING_POLITE_SHARE


def _looks_like_a_meeting(turns: Sequence[tuple[int, str, str]], users: Sequence[str]) -> bool:
    if len(users) < MEETING_MIN_TURNS:
        return False
    polite = sum(1 for text in users if _POLITE.search(text))
    if polite / len(users) < MEETING_POLITE_SHARE:
        return False
    long_turns = sum(
        1 for text in users if len(_SYLLABLE.findall(text)) >= MEETING_LONG_TURN_SYLLABLES
    )
    if long_turns / len(users) >= MEETING_LONG_SHARE:
        return True
    run = longest = 0
    for _, role, _ in turns:
        run = run + 1 if role == "user" else 0
        longest = max(longest, run)
    return longest >= MEETING_UNANSWERED_RUN


# --- the sidecar -------------------------------------------------------------


class QualitySidecar:
    """`memory/quality.jsonl`: the labels a rebuild cannot work out again.

    Append-only JSON lines, one per labelling, newest last. Only non-`ok` labels
    and owner rulings are ever written, so an install where nothing was overheard
    has no file at all.

    A line holds the key and the label, never the words: the content is already in
    the log, and a second copy of a private conversation is a second thing to
    leak. The price of keying by `(log_file, ts, sha1(content))` rather than by
    position is that two identical transcripts in the same second share a label -
    which they would have been given anyway.
    """

    def __init__(self, data_dir: Path) -> None:
        self._path = Path(data_dir) / SIDECAR_PATH

    @staticmethod
    def key(log_file: str, ts: str, content: str) -> str:
        digest = hashlib.sha1(content.encode("utf-8"), usedforsecurity=False).hexdigest()
        return f"{log_file}|{ts}|{digest}"

    def record(
        self,
        log_file: str,
        ts: str,
        content: str,
        quality: Quality,
        reason: str | None,
        by: LabelledBy,
    ) -> None:
        """Append one label, durably. Raises if it cannot - the caller must not go
        on to write a row whose label would not survive a rebuild."""
        line = json.dumps(
            {
                "key": self.key(log_file, ts, content),
                "quality": quality,
                "reason": reason,
                "by": by,
            },
            ensure_ascii=False,
        )
        # Same durability as `log.append`, for the same reason: this file is an
        # original, and the mirror it is ahead of is fsynced on every commit.
        secure_dir(self._path.parent)
        is_new = not self._path.exists()
        with open_private_append(self._path) as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        if is_new:
            _fsync_dir(self._path.parent)

    def load(self) -> dict[str, tuple[Quality, str | None, str]]:
        """`{key: (quality, reason, by)}`, the newest line per key winning -
        except that a classifier line never replaces an owner's.

        A line that does not parse, or names a label the schema would refuse, is
        skipped: a torn tail or a hand edit should cost one label, not the
        startup that reads this.
        """
        if not self._path.exists():
            return {}
        labels: dict[str, tuple[Quality, str | None, str]] = {}
        text = self._path.read_bytes().decode("utf-8", errors="replace")
        for line in text.splitlines():
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if not isinstance(entry, dict):
                continue
            key, quality, by = entry.get("key"), entry.get("quality"), entry.get("by")
            reason = entry.get("reason")
            if not isinstance(key, str) or quality not in QUALITIES:
                continue
            if by not in ("classifier", "owner"):
                continue
            if reason is not None and not isinstance(reason, str):
                continue
            current = labels.get(key)
            if current is not None and current[2] == "owner" and by != "owner":
                continue
            labels[key] = (quality, reason, by)
        return labels


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


# --- the write-through -------------------------------------------------------


class QualityDoor:
    """The one way a label is written: the sidecar, then the mirror.

    `daemon/app.py` builds one for the voice `Companion`; the admin builds one per
    flip. Everything that labels goes through `label`, so the order and the
    owner-is-sticky rule exist in exactly one place.
    """

    def __init__(
        self, store: Store, sidecar: QualitySidecar, *, wake_aliases: Sequence[str] = ()
    ) -> None:
        self._store = store
        self._sidecar = sidecar
        self._wake_aliases = tuple(wake_aliases)

    def label(
        self,
        message_id: int,
        quality: Quality,
        reason: str | None,
        *,
        by: LabelledBy = "classifier",
    ) -> bool:
        """Label one row. False when nothing was changed: no such row, a label it
        already carries, or the classifier asking about a row the owner ruled on.

        The refusals come *before* the sidecar write. Checked afterwards, a
        refused relabel would already be on disk, and the next rebuild would read
        it back as the label.
        """
        row = self._store.messages_by_ids([message_id]).get(int(message_id))
        if row is None:
            return False
        if by == "classifier" and row["quality_by"] == "owner":
            return False
        if (row["quality"], row["quality_reason"], row["quality_by"]) == (quality, reason, by):
            return False
        self._sidecar.record(row["log_file"], row["ts"], row["content"], quality, reason, by)
        return self._store.set_message_quality(message_id, quality, reason, by=by)

    def label_session(self, since: datetime) -> int:
        """Judge the voice session that began at `since`, now that it is over.
        Returns how many rows were set aside.

        Rows that already carry a label keep it: `noise` is the more specific
        finding about a row, and an owner's ruling is not the classifier's to
        revisit.
        """
        rows = self._store.voice_session_rows(since)
        labels = classify_session(
            _turns(rows),
            wake_aliases=self._wake_aliases,
            acted=session_acted(self._store, rows),
        )
        changed = 0
        for row in rows:
            found = labels.get(int(row["id"]))
            if found is None or row["quality"] != "ok":
                continue
            changed += self.label(int(row["id"]), found[0], found[1])
        return changed


ACTING_TOOLS = frozenset(
    {
        "remember",
        "correct_memory",
        "run_command",
        "open_path",
        "write_file",
        "notify",
        "desktop",
        "delegate_task",
        "send_message",
        "quiet_until",
        "proactive_preference",
        "start_screen_share",
    }
)
"""The calls that change something or write a memory: one in a session means the
owner was talking to the daemon (docs/adr/0028, Corrections R7, review round 1).
Not the ones that only look - recall, see_screen, list_dir, read_file,
system_state, web_search, fetch_page: the model calls those on its own, and a
meeting it overheard would have counted as a conversation."""

MCP_SEPARATOR = "__"
"""How a connected server's tool is named, `<server>__<tool>`
(`daemon.tools.mcp.NAME_SEPARATOR`). Whether such a call only read is not in the
action record, so every one counts."""


def session_acted(store: Store, rows: Sequence[sqlite3.Row]) -> bool:
    """Was anything done on the owner's request in the session these rows belong
    to: an action record written live (`reindexed = 0`) under its id, of a tool
    that changes something or writes a memory (`ACTING_TOOLS`), or a connected
    server's. Only an owner's turn leaves one (`Companion.run_tools`)."""
    sessions = {row["session_id"] for row in rows if row["session_id"] is not None}
    return any(
        not action["reindexed"]
        and (action["tool"] in ACTING_TOOLS or MCP_SEPARATOR in action["tool"])
        for session_id in sessions
        for action in store.actions_for_session(session_id)
    )


def _turns(rows: Sequence[sqlite3.Row]) -> list[tuple[int, str, str]]:
    return [(int(row["id"]), row["role"], row["content"]) for row in rows]


# --- the one-time backfill ---------------------------------------------------

BACKFILL_SESSION_GAP_SECONDS = 120
"""Where a log written before the door existed is cut into sessions. A live
session knows when it began; an old one has to be inferred, and a session closes
itself after 30 s of silence, so two minutes without a row is a boundary with room
for a slow tool call. Erring long merges two sessions, and a merged session that
addressed the daemon anywhere stays `ok` - the safe direction."""


def plan_backfill(
    rows: Sequence[sqlite3.Row], *, wake_aliases: Sequence[str] = ()
) -> dict[int, tuple[Quality, str]]:
    """What the rules would label among `rows` (voice rows, in order), touching
    nothing. Separate from `label_backfill` so the cleanup command can print a
    proposal before the owner agrees to it."""
    planned: dict[int, tuple[Quality, str]] = {}
    session: list[sqlite3.Row] = []

    def close() -> None:
        planned.update(classify_session(_turns(session), wake_aliases=wake_aliases))
        for row in session:
            if row["role"] != "user":
                continue
            quality, reason = classify_utterance(row["content"])
            if reason is not None:
                # After the session's verdict, so it wins: the row was never
                # speech, whatever the room around it was doing.
                planned[int(row["id"])] = (quality, reason)

    for row in rows:
        gap = timedelta(seconds=BACKFILL_SESSION_GAP_SECONDS)
        if session and from_iso(row["ts"]) - from_iso(session[-1]["ts"]) > gap:
            close()
            session = []
        session.append(row)
    if session:
        close()
    return planned


def label_backfill(
    store: Store, sidecar: QualitySidecar, *, wake_aliases: Sequence[str] = ()
) -> dict[Quality, int]:
    """Label a log that predates the door, with the same rules. Returns what this
    run did: rows newly labelled per label, and under `ok` the voice rows it
    looked at and left alone.

    Only rows still carrying the classifier's default are considered, so it is
    safe to run twice and never touches an owner's ruling. Rebuilt rows are out of
    reach by construction - `reindex` restores them as `interactive`/`text` - which
    is the reason labels are in a sidecar at all.
    """
    rows = store.voice_session_rows(datetime(1970, 1, 1, tzinfo=UTC))
    planned = plan_backfill(rows, wake_aliases=wake_aliases)
    door = QualityDoor(store, sidecar, wake_aliases=wake_aliases)
    counts: dict[Quality, int] = {"ok": 0, "ambient": 0, "noise": 0}
    for row in rows:
        if row["quality"] != "ok" or row["quality_by"] != "classifier":
            continue
        found = planned.get(int(row["id"]))
        if found is None:
            counts["ok"] += 1
        elif door.label(int(row["id"]), found[0], found[1]):
            counts[found[0]] += 1
    return counts
