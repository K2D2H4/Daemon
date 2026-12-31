"""What is always in front of the model, read without a search.

Two lists (docs/design/2026-12-31-living-memory-design.md C, D): the standing
instructions in force - what the owner asked for "from now on" - and the facts. The
text path already gets the facts with every search (`MemoryRecall._curated_tier`);
a voice session is opened before anything has been said, so there is no query to
search with, and a wake has none either. This is the read for a moment like that.

**No model call and no embedder call**: two indexed reads of `memory_entries`. It
runs on every text turn and at the opening of every voice session, which is the
latency path (docs/CONTRACTS.md 2).

A memory that is `pending` is in neither list. The store's two reads leave it out,
and nothing here adds it back: it was stored in a session that had read somebody
else's text, and it is not in force until a later pass has checked it
(docs/adr/0028).
"""

from __future__ import annotations

import json
import logging
import re
import shlex
import sqlite3
from pathlib import PurePath
from typing import Any

from daemon.clock import parse_iso
from daemon.memory.base import RecalledItem
from daemon.memory.recall import curated_item
from daemon.memory.store import Store

logger = logging.getLogger(__name__)

STANDING_ROWS = 500
"""How many rows either list reads. Not the limit that decides what is shown: the
block has a ceiling in characters for each list (`daemon/companion.py`), and says
how many it left out. This is far above what either ceiling admits, so that count
is true and a row limit never cuts first, unseen."""

_KEEP_REQUEST = re.compile(
    r"기억\s?해\s?(?:줘|둬|놔|놓|두|줄|주)"  # 기억해 줘 / 둬 / 놔 / 놓고 / 두고 / 줄래 / 주세요
    r"|기억해(?=\s*(?:[.!~]|$))"  # 기억해. - the plain imperative, not 기억해?
    r"|기억해(?=\s*[,:])(?![^?]*\?)"  # 기억해, / 기억해: 금요일 회의야 - not 기억해, 아니면 잊었어?
    r"|잊지\s?마(?!(?:요|세요)?\s*\?)"  # not 잊지 마? / 마요? / 마세요?
    # Not 저장해도 돼? / 저장해야 하나? / 메모해? - 메모해 줄래? still asks.
    r"|메모\s?해(?!\s?(?:도|야))(?!\s*\?)"
    r"|적어\s?(?:둬|놔|줘)"
    r"|알아\s?(?:둬|놔)"
    r"|챙겨\s?(?:둬|놔|줘)"
    # Not when a question follows: "꼭 기억하지?", "잊지 말고 챙겼어?".
    r"|꼭\s?기억(?!\s?나)(?![^?]*\?)"
    r"|잊지\s?말고(?![^?]*\?)"
)
_FROM_NOW_ON = re.compile(
    r"(?:앞으로|다음부터|이제부터).*?"
    r"(?:줘|주세요|줄래|주고|주면|주라|해라|하세요|해요(?!\s*\?)|하자|하지\s?마|말아|불러|부탁"
    r"|해(?=\s*(?:[.!~,]|$)))",
    re.S,
)
""""앞으로 …" with a request after it: "앞으로 요체로 말해", "이제부터 대현 님이라고 불러",
"앞으로 이거 실행해 주면 돼". Not "앞으로 가 봐" or "앞으로 뭐 해?"."""


_SAVE_REQUEST = re.compile(r"저장\s?해(?!\s?(?:도|야))(?!\s*\?)")
_A_FILE = re.compile(
    r"파일|문서|\.(?:pdf|docx?|xlsx?|pptx?|hwp|txt|md|csv|json|png|jpe?g|gif|zip|key|pages"
    r"|numbers|mp3|mp4|mov)(?![A-Za-z0-9])",
    re.I,
)
""""이 파일 저장해 줘", "report.pdf 저장해": saving a file, not keeping a memory. Only
for 저장해, the word a file is saved with. A short list of extensions, not a pattern: an
address, a number or a domain has a dot too ("192.168.0.12", "1.75", "naver.com")."""


def asks_to_remember(text: str) -> bool:
    """Does this sentence of the owner's ask for something to be kept (docs/adr/0028,
    corrections of 2027-01-01, R1 and review round 1).

    Request forms only: "기억해 줘/둬/놔", "잊지 마", "저장해", "메모해", "적어 둬", "알아
    둬", "챙겨 둬/놔/줘", "꼭 기억" and "잊지 말고" with no question after them, and
    "앞으로 / 다음부터 / 이제부터" with a request. Not a quiz or a recollection -
    "기억나?", "강아지 이름 기억해?", "기억하지?", "기억함" - and not a word that merely
    holds the letters: 적어도, 메모리, 메모장, 저장소. Not "저장해도 돼?", "저장해야 하나?"
    or "메모해?", and not "저장해" said about a file ("이 파일 저장해 줘"). "기억해," with
    a comma or a colon after it asks too ("기억해, 금요일 회의야"), unless a question
    follows; "잊지 마?", "잊지 마요?" and "잊지 마세요?" do not.

    The one definition: reflection reads a save as asked for by it, and this module
    binds a call only to an instruction that was. Read off one sentence, the one the
    save was bound to, never off the rest of what it cites.
    """
    return bool(
        _KEEP_REQUEST.search(text)
        or _FROM_NOW_ON.search(text)
        or (_SAVE_REQUEST.search(text) and not _A_FILE.search(text))
    )


def _usable(row: sqlite3.Row) -> bool:
    """May this row be evidence: the owner's own words, to the daemon.

    All four are columns (docs/CONTRACTS.md non-negotiable 3). `messages_for_day`
    already filters on `quality`, so that clause is redundant today - on purpose:
    this function is the rule, and it must not start depending on what a query
    upstream of it happens to leave out.

    **Not the request of a handed-over task** (`channel = 'delegate'`,
    `daemon/delegation.py`). That row is `user` and `owner` because the owner
    asked by voice, and its words are the voice model's paraphrase, written
    after whatever that model had read. What the owner said is the voice row.
    """
    return (
        row["role"] == "user"
        and row["origin"] == "owner"
        and row["quality"] == "ok"
        and row["channel"] != "delegate"
    )


def eligible(row: sqlite3.Row) -> bool:
    """May this row be read by a pass at all. `Store.messages_for_day`'s filter,
    for rows that were fetched by session instead of by day - its docstring has
    the reason for each clause."""
    return (
        row["session_kind"] in ("interactive", "voice")
        and row["origin"] != "untrusted"
        and not row["reindexed"]
        and row["quality"] == "ok"
    )


def asked_for(store: Store, row: sqlite3.Row) -> bool:
    """Did the owner ask for this memory to be kept (docs/adr/0028, Corrections R1,
    review rounds 1 and 2). The one rule: a pass reads a save as asked for by it
    (`Reflection._asked`), and only such an instruction is bound to a call
    (`StandingReader.bound_actions`).

    Read off one sentence: the one it was bound to - its quote, which is the
    typed turn's message or the spoken utterance bound after the call - and only
    while a row it cites with those words is still the owner's usable words. Never
    off the other rows it cites: a spoken save cites the conversation's last few
    lines, and in v0.1.104 "이것도 좀 기억해줄래?", the request behind one save, sat
    among the rows of the next two, which nobody had asked to keep. A quote that
    matches no such row asks for nothing."""
    quote = str(row["quote"] or "")
    if not quote:
        return False
    ids = [int(item) for item in json.loads(row["evidence"])]
    cited = store.messages_by_ids(ids)
    return any(
        str(cited[item]["content"]).startswith(quote)
        and _usable(cited[item])
        and eligible(cited[item])
        for item in ids
        if item in cited
    ) and asks_to_remember(quote)


BINDABLE_TOOLS = ("open_path", "run_command")
"""The calls an instruction can be bound to: what "X 하면 이거 실행해 줘" points at."""

BoundCall = tuple[str, dict[str, Any]]
"""A tool's name and the one argument that says what it starts."""

_TOKEN_EDGE = r"A-Za-z0-9_./~-"
"""What may not stand right before a path or file name for the body to name it: a
longer name may not, a space or a Korean word may."""

_TOKEN_AFTER = r"A-Za-z0-9_/~-"
"""The same for what follows, less the full stop that ends a sentence. A Korean
particle may follow ("start.command를")."""


class StandingReader:
    """The standing instructions and the facts, as the items a prompt is rendered from."""

    def __init__(self, store: Store) -> None:
        self._store = store

    def instructions(self, limit: int = STANDING_ROWS) -> list[RecalledItem]:
        """Standing instructions in force, newest first: when a budget cuts the
        list, what survives is the latest thing the owner asked for.

        One whose origin is `untrusted` is left out and logged. Nothing writes such
        a row - an instruction is stored only on the owner's own words
        (docs/adr/0028) - and this is the backstop for the day something does: text
        from elsewhere must not be read as "the owner told you to". Not "only the
        owner's": a `daemon reindex` brings an instruction back as `system`, and it
        is still in force.
        """
        items = []
        for row in self._store.active_instructions(limit):
            if row["origin"] == "untrusted":
                logger.warning(
                    "standing: instruction %s has an untrusted origin and is not injected",
                    row["id"],
                )
                continue
            items.append(curated_item(row, triggered=False))
        return items

    def bound_actions(self) -> dict[int, BoundCall]:
        """The call each standing instruction is followed with, by entry id, for the
        instructions that have one (docs/adr/0028, corrections of 2027-01-01, R6).

        "기타 연습 사이트 띄워 달라고 하면 이거 바로 실행해 줘" points at a call the
        owner had just watched run. The instruction's words name it loosely ("Guitar
        폴더의 start.command"); the call says exactly what was started. So an
        instruction is bound to an `open_path` or `run_command` whose target its
        words name - not a call made from somebody else's text, not one rebuilt from
        the markdown, and not a fallback the words do not name. Which one (review
        round 1, `_bound_call`): one the save cited before any other of its
        conversation; of those, one whose whole target - or folder and file name -
        the words name before one named by its file name alone; and then the one
        nearest the moment it was said. Never simply the last: a later run of
        another project's start.command in the same conversation took the binding,
        and the exemption with it. Once the conversation is settled the choice is
        written into the row (`freeze_bindings`) and does not move again.

        What the call was run with stays on it - a command's `effect` - so that
        the one the owner watched is the one compared (`Companion.remembered_call`).

        Only for an instruction in force that is the owner's own and that they asked
        to be kept (`asks_to_remember`): the call is shown on its line, and the command
        gate does not hold it for what was read since (`Companion.remembered_call`).
        A rebuilt instruction has no conversation and gets none.

        Indexed reads only, no model call (docs/CONTRACTS.md 2).
        """
        bound: dict[int, BoundCall] = {}
        for row in self._store.active_instructions(STANDING_ROWS):
            found = self._bound(row)
            if found is not None:
                bound[int(row["id"])] = found[1]
        return bound

    def _bound(self, row: sqlite3.Row) -> tuple[int, BoundCall, bool] | None:
        """The action id, the call and whether the save cited it, for one row; None
        when it has no call. A row that cannot be read is logged and has none: one
        bad row does not take every other instruction's call with it."""
        try:
            if row["origin"] != "owner" or not row["session_id"] or not self._asked(row):
                return None
            return _bound_call(row, *self._candidates(row))
        except (ValueError, TypeError, sqlite3.Error):
            logger.exception("standing: the call of instruction %s could not be read", row["id"])
            return None

    def _asked(self, row: sqlite3.Row) -> bool:
        # The rule a pass reads it by, evidence included (review round 2).
        return asked_for(self._store, row)

    def _candidates(self, row: sqlite3.Row) -> tuple[list[sqlite3.Row], list[sqlite3.Row]]:
        """The calls the save cites, and the other calls of its conversation.

        Never one made at or after the first outside text of its conversation or
        of the near one before it - the cut `Reflection._grounds` makes for a
        pass reading both (review round 4): a page read there and an address
        opened here is the page's address, whatever road the instruction took."""
        cited_ids = [int(i) for i in json.loads(row["evidence_actions"] or "[]")]
        cited = self._store.actions_by_ids(cited_ids)
        session = self._store.actions_for_session(row["session_id"])
        rest = [a for a in session if int(a["id"]) not in cited]
        cut = _outside_from(self._store, row["session_id"])

        def usable(actions: Any) -> list[sqlite3.Row]:
            return [
                a
                for a in actions
                if a["tool"] in BINDABLE_TOOLS
                and not a["outside"]
                and not a["reindexed"]
                and (cut is None or (a["ts"], int(a["id"])) < cut)
            ]

        return usable(cited.values()), usable(rest)

    def facts(self, limit: int = STANDING_ROWS) -> list[RecalledItem]:
        """The facts, most important first, with no query to rank them by. The same
        rows the search's curated tier injects, less the trigger ordering.

        A `no_mention` fact is left out: there is no query here that could have
        named it."""
        return [
            curated_item(row, triggered=False)
            for row in self._store.active_entries(limit)
            if not row["no_mention"]
        ]


def _outside_from(store: Store, session_id: str) -> tuple[str, int] | None:
    """Where outside text first came in: the first `outside` call or untrusted row
    of this conversation or of the one that ended `NEAR_SESSION` or less before
    it began, as `(ts, action id)` (0 for a row); None when none did."""
    # Here and not at the top: `daemon.reflection` imports this module.
    from daemon.reflection import NEAR_SESSION, _session_start

    rows = store.session_rows(session_id)
    starts = [parse_iso(r["ts"]) for r in rows[:1]]
    opened = _session_start(session_id)
    if opened is not None:
        starts.append(opened)
    read = [session_id]
    if starts:
        first = min(starts)
        before = [
            other
            for other in store.sessions_between(first - NEAR_SESSION, first)
            if other["session_id"] != session_id and parse_iso(other["last_ts"]) <= first
        ]
        if before:
            read.append(max(before, key=lambda other: other["last_ts"])["session_id"])
    firsts = [
        (a["ts"], int(a["id"])) for sid in read for a in store.actions_for_session(sid)
        if a["outside"]
    ]
    firsts += [
        (r["ts"], 0) for sid in read for r in store.session_rows(sid) if r["origin"] == "untrusted"
    ]
    return min(firsts, default=None)


def freeze_bindings(store: Store, session_id: str) -> dict[int, int]:
    """Write into each instruction of this conversation the call it is bound to,
    when that call is not one the save cited, returning {entry id: action id}.

    Called when the conversation is settled (`Reflection.run_session`), when its
    calls are all on record: the id is appended to the row's `evidence_actions`,
    and from then on `_bound_call` takes it as cited, before any call made later.
    No schema change - the column exists for what a memory rests on, and this is
    that. A row already bound to a call it cites is left as it is."""
    reader = StandingReader(store)
    frozen: dict[int, int] = {}
    for row in store.active_instructions(STANDING_ROWS):
        if row["session_id"] != session_id:
            continue
        found = reader._bound(row)
        if found is None or found[2]:
            continue
        cited = [int(i) for i in json.loads(row["evidence_actions"] or "[]")]
        store.set_entry_evidence_actions(int(row["id"]), [*cited, found[0]], commit=False)
        frozen[int(row["id"])] = found[0]
    if frozen:
        store.conn.commit()
    return frozen


def _bound_call(
    row: sqlite3.Row, cited: list[sqlite3.Row], rest: list[sqlite3.Row]
) -> tuple[int, BoundCall, bool] | None:
    """The call of `row`'s save: one it cites first, then one of its conversation;
    within each, the best named (`_names`) and then the nearest the save."""
    said = parse_iso(row["observed_at"] or row["created_at"])
    for actions, was_cited in ((cited, True), (rest, False)):
        best: tuple[tuple[int, float, int], int, BoundCall] | None = None
        for action in actions:
            call = _as_call(action)
            if call is None:
                continue
            rank = _names(row["body"], call[1][_ARGUMENT[call[0]]])
            if not rank:
                continue
            key = (-rank, abs((parse_iso(action["ts"]) - said).total_seconds()), int(action["id"]))
            if best is None or key < best[0]:
                best = (key, int(action["id"]), call)
        if best is not None:
            return best[1], best[2], was_cited
    return None


_ARGUMENT = {"open_path": "target", "run_command": "command"}


def _as_call(action: sqlite3.Row) -> BoundCall | None:
    """An action record as the call it was: what it started, and the `effect` a
    command was run with."""
    try:
        arguments = json.loads(action["arguments"])
    except ValueError:
        return None
    if not isinstance(arguments, dict):
        return None
    key = _ARGUMENT[action["tool"]]
    value = arguments.get(key)
    if not isinstance(value, str) or not value.strip():
        return None
    call: dict[str, Any] = {key: value.strip()}
    if isinstance(arguments.get("effect"), str):
        call["effect"] = arguments["effect"]
    return str(action["tool"]), call


def _names(body: str, target: str) -> int:
    """How the instruction's text names this target: 2 for the whole of it, or -
    for a single path - its file name with the folder it is in ("…/Users/me/Guitar
    폴더의 start.command 파일", or "Guitar 폴더의"); 1 for the file name alone; 0 for
    not at all."""
    if _stands_in(body, target) or _stands_in(body, target.rstrip("/")):
        return 2
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", target):
        return 0
    try:
        words = shlex.split(target)
    except ValueError:
        return 0
    if len(words) != 1:
        return 0
    path = PurePath(words[0].rstrip("/"))
    if len(path.name) < 3 or not _stands_in(body, path.name):
        return 0
    folder = path.parent
    if str(folder) not in ("", ".", "/") and (
        _stands_in(body, str(folder)) or (len(folder.name) >= 3 and _stands_in(body, folder.name))
    ):
        return 2
    return 1


def _stands_in(body: str, token: str) -> bool:
    if not token:
        return False
    pattern = rf"(?<![{_TOKEN_EDGE}]){re.escape(token)}(?![{_TOKEN_AFTER}])"
    return re.search(pattern, body) is not None
