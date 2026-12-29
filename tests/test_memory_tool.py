"""`correct_memory`: the owner says a remembered fact is wrong or over, and it is
out of the next turn's injection (docs/design/2026-12-29-memory-foundation-design.md
section 6).

Two halves, and they are tested through different doors on purpose. What the tool
*does* is driven through `CorrectMemory.run`. Who may reach it is driven through
`ToolRunner`, because the origin gate is `ToolPolicy.decide` (docs/CONTRACTS.md 10)
and a test that called `run` directly would be testing a gate the tool does not
own.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from daemon.llm.base import ToolCall
from daemon.memory import curated
from daemon.memory.base import LoggedMessage
from daemon.memory.store import Store
from daemon.tools.base import Registry, ToolError
from daemon.tools.memory_tool import CORRECT_TOOL_NAME, CorrectMemory
from daemon.tools.policy import ToolPolicy
from daemon.tools.runner import ToolRunner, TurnContext
from daemon.tools.schema import is_flat_schema

LEARNED = datetime(2026, 8, 3, 7, 14, tzinfo=UTC)
SAID = datetime(2026, 8, 20, 11, 0, tzinfo=UTC)
LOG_FILE = "memory/log/2026-08-20.md"


@pytest.fixture
def store(db: Any) -> Store:
    return Store(db)


@pytest.fixture
def tier(data_dir: Path, store: Store) -> curated.CuratedMemory:
    return curated.CuratedMemory(data_dir, store)


@pytest.fixture
def tool(tier: curated.CuratedMemory, store: Store) -> CorrectMemory:
    return CorrectMemory(tier, store)


async def _fact(tier: curated.CuratedMemory, body: str = "스타벅스에서 일한다") -> int:
    return await tier.add(body, kind="state", observed_at=LEARNED, evidence=(41,), now=LEARNED)


def _say(
    store: Store,
    text: str,
    *,
    role: str = "user",
    origin: str = "owner",
    session_kind: str = "interactive",
    modality: str = "text",
    second: int = 0,
) -> int:
    """One mirrored message, the way the loop has written the owner's turn down by
    the time a tool runs (daemon/loop.py records before it calls the model)."""
    return store.insert_message(
        LoggedMessage(
            ts=SAID.replace(second=second),
            role=role,
            content=text,
            origin=origin,
            session_kind=session_kind,
            modality=modality,
            channel="telegram" if modality == "text" else "voice",
        ),
        log_file=LOG_FILE,
    )


def _row(store: Store, fact_id: int) -> dict[str, Any]:
    row = store.conn.execute("SELECT * FROM memory_entries WHERE id = ?", (fact_id,)).fetchone()
    return dict(row)


def _runner(tool: CorrectMemory, store: Store, *, mode: str = "full") -> ToolRunner:
    registry = Registry()
    registry.register(tool)
    return ToolRunner(registry, ToolPolicy(store, mode=mode), store)  # type: ignore[arg-type]


def _call(fact_id: int, action: str = "expire") -> ToolCall:
    return ToolCall(
        id="c1",
        name=CORRECT_TOOL_NAME,
        arguments={"fact_id": fact_id, "action": action, "note": "이제 아니래"},
    )


# --- what it does ------------------------------------------------------------


async def test_expire_removes_fact_from_next_injection(
    tool: CorrectMemory, tier: curated.CuratedMemory, store: Store, data_dir: Path
) -> None:
    fact = await _fact(tier)
    keep = await _fact(tier, "연희동에 산다")
    said = _say(store, "나 이제 스타벅스 안 다녀. 그거 이제 아니야.")

    out = await tool.run({"fact_id": fact, "action": "expire", "note": "그만뒀다고 함"})

    # What the next turn is given: `Store.active_entries` is the one read both the
    # injection (`recall._curated_tier`) and `CuratedMemory.entries` make.
    assert tier.entries() == ["연희동에 산다"]
    assert [int(row["id"]) for row in store.active_entries()] == [keep]
    row = _row(store, fact)
    assert (row["status"], row["status_reason"], row["status_by"]) == (
        "expired",
        "owner_correction",
        "correction",
    )
    # The owner's own sentence is the evidence, appended to what the fact already
    # cited rather than replacing it.
    assert json.loads(row["evidence"]) == [41, said]
    # Markdown first: the fact moved down the file, it did not leave it.
    parsed = curated.read_core(data_dir)
    assert parsed.active == ["연희동에 산다"]
    assert parsed.history == ["스타벅스에서 일한다"]
    assert "만료" in curated.core_path(data_dir).read_text(encoding="utf-8")
    assert f"#{fact}" in out and "스타벅스에서 일한다" in out


async def test_retire_means_it_was_never_true(
    tool: CorrectMemory, tier: curated.CuratedMemory, store: Store, data_dir: Path
) -> None:
    fact = await _fact(tier, "고양이를 키운다")
    said = _say(store, "나 고양이 키운 적 없는데? 그거 틀렸어.")

    await tool.run({"fact_id": fact, "action": "retire", "note": "키운 적 없음"})

    row = _row(store, fact)
    assert (row["status"], row["status_reason"], row["status_by"]) == (
        "retired",
        "owner_correction",
        "correction",
    )
    assert json.loads(row["evidence"]) == [41, said]
    assert "철회" in curated.core_path(data_dir).read_text(encoding="utf-8")


async def test_a_correction_is_not_a_confirmation(
    tool: CorrectMemory, tier: curated.CuratedMemory, store: Store
) -> None:
    """The sentence that ended a fact must not read as the last one to support it.
    A restore would otherwise bring the fact back stamped "confirmed" on the very
    day the owner said it was wrong."""
    fact = await _fact(tier)
    before = _row(store, fact)["last_confirmed_at"]
    _say(store, "그거 이제 아니야")

    await tool.run({"fact_id": fact, "action": "expire", "note": ""})

    assert _row(store, fact)["last_confirmed_at"] == before


async def test_unknown_fact_id_is_a_tool_error(
    tool: CorrectMemory, tier: curated.CuratedMemory, store: Store, data_dir: Path
) -> None:
    fact = await _fact(tier)
    _say(store, "그거 이제 아니야")
    before = curated.core_path(data_dir).read_text(encoding="utf-8")

    with pytest.raises(ToolError, match="no remembered fact #999"):
        await tool.run({"fact_id": 999, "action": "expire", "note": "?"})

    assert _row(store, fact)["status"] == "active"
    assert curated.core_path(data_dir).read_text(encoding="utf-8") == before


async def test_already_expired_is_reported_not_repeated(
    tool: CorrectMemory, tier: curated.CuratedMemory, store: Store, data_dir: Path
) -> None:
    fact = await _fact(tier)
    _say(store, "그거 이제 아니야")
    await tool.run({"fact_id": fact, "action": "expire", "note": "첫 번째"})
    first = _row(store, fact)
    file_before = curated.core_path(data_dir).read_bytes()
    _say(store, "아까 말했잖아, 그거 아니라고", second=30)

    out = await tool.run({"fact_id": fact, "action": "retire", "note": "두 번째"})

    assert "already" in out and "expired" in out
    # Neither repeated nor quietly converted from "over" to "never true".
    assert _row(store, fact) == first
    assert curated.core_path(data_dir).read_bytes() == file_before


@pytest.mark.parametrize("fact_id", ["{id}", "#{id}", " #{id} ", 0.0])
async def test_the_id_is_read_the_ways_a_model_writes_it(
    tool: CorrectMemory, tier: curated.CuratedMemory, store: Store, fact_id: Any
) -> None:
    """The injection shows `[#7]`, and a model handed that passes back 7, "7",
    "#7" or - Gemini decodes every JSON number as a float - 7.0."""
    fact = await _fact(tier)
    _say(store, "그거 이제 아니야")
    given = float(fact) if isinstance(fact_id, float) else fact_id.format(id=fact)

    await tool.run({"fact_id": given, "action": "expire", "note": ""})

    assert _row(store, fact)["status"] == "expired"


@pytest.mark.parametrize("fact_id", [True, 1.5, "일번", "", None, [1], -1])
async def test_an_id_that_is_not_one_is_refused(
    tool: CorrectMemory, tier: curated.CuratedMemory, store: Store, fact_id: Any
) -> None:
    """`True` is the one that matters: `bool` is an `int`, and `int(True)` is fact
    #1 - a fact the model never named."""
    fact = await _fact(tier)
    assert fact == 1
    _say(store, "그거 이제 아니야")

    with pytest.raises(ToolError):
        await tool.run({"fact_id": fact_id, "action": "expire", "note": ""})

    assert _row(store, fact)["status"] == "active"


async def test_cannot_create_or_edit_body(
    tool: CorrectMemory, tier: curated.CuratedMemory, store: Store, data_dir: Path
) -> None:
    """It ends facts. It cannot write one, reword one, restore one or delete one:
    the schema names no argument that could, anything extra is never read, and no
    action outside the two is accepted."""
    fact = await _fact(tier)
    _say(store, "그거 이제 아니야")
    assert set(tool.spec.parameters["properties"]) == {"fact_id", "action", "note"}
    assert tool.spec.parameters["properties"]["action"]["enum"] == ["expire", "retire"]

    for action in ("active", "restore", "delete", "edit", "create", "", None):
        with pytest.raises(ToolError, match="action must be"):
            await tool.run({"fact_id": fact, "action": action, "note": "", "body": "새 사실"})
    assert _row(store, fact)["status"] == "active"

    await tool.run(
        {
            "fact_id": fact,
            "action": "expire",
            "note": "그만둠",
            "body": "투썸에서 일한다",
            "status": "active",
            "importance": 10,
            "supersession_key": "job",
        }
    )

    rows = store.conn.execute("SELECT * FROM memory_entries").fetchall()
    assert len(rows) == 1, "nothing was created"
    row = rows[0]
    assert (row["body"], row["status"], row["importance"], row["supersession_key"]) == (
        "스타벅스에서 일한다",
        "expired",
        5,
        None,
    )
    assert "투썸" not in curated.core_path(data_dir).read_text(encoding="utf-8")


async def test_a_failed_markdown_write_changes_nothing(
    tool: CorrectMemory,
    tier: curated.CuratedMemory,
    store: Store,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-negotiable 1, including the evidence: it rides the same transaction as
    the status, so a correction that did not reach the file leaves no trace in the
    mirror either."""
    fact = await _fact(tier)
    _say(store, "그거 이제 아니야")
    before = _row(store, fact)

    def full_disk(*_a: object, **_k: object) -> None:
        raise OSError("No space left on device")

    monkeypatch.setattr(curated, "write_private_replace", full_disk)
    with pytest.raises(OSError):
        await tool.run({"fact_id": fact, "action": "expire", "note": ""})

    assert not store.conn.in_transaction
    assert _row(store, fact) == before


# --- who may reach it: the origin gate (docs/CONTRACTS.md 10) -----------------


@pytest.mark.parametrize("mode", ["full", "allowlist", "ask"])
async def test_the_owner_turn_runs_it_in_every_mode(
    tool: CorrectMemory, tier: curated.CuratedMemory, store: Store, mode: str
) -> None:
    """No approval round, by the owner's decision - and `allowlist` is the mode a
    voice session is pinned to, where a guarded tool with no argv is refused
    outright (daemon/tools/policy.py)."""
    fact = await _fact(tier)
    _say(store, "그거 이제 아니야")

    outcome = await _runner(tool, store, mode=mode).execute(
        [_call(fact)], TurnContext(origin="owner", channel="telegram", sender_id="1")
    )

    assert outcome.results[0].ok, outcome.results[0].content
    assert outcome.approvals == []
    assert _row(store, fact)["status"] == "expired"
    audit = store.recent_tool_calls(1)[0]
    # The note has no column on the fact; the audit row is where it is kept.
    assert audit["ran"] == 1 and "이제 아니래" in audit["arguments"]


async def _refused_unchanged(
    tool: CorrectMemory,
    tier: curated.CuratedMemory,
    store: Store,
    data_dir: Path,
    origin: str,
) -> None:
    fact = await _fact(tier)
    # An owner row sits newest in the log, so the only thing that can refuse this
    # is the turn's origin.
    _say(store, "그거 이제 아니야")
    before = _row(store, fact)
    file_before = curated.core_path(data_dir).read_bytes()

    outcome = await _runner(tool, store).execute(
        [_call(fact)], TurnContext(origin=origin, channel="telegram", sender_id=None)
    )

    result = outcome.results[0]
    assert not result.ok and result.content.startswith("refused:")
    assert _row(store, fact) == before
    assert curated.core_path(data_dir).read_bytes() == file_before
    audit = store.recent_tool_calls(1)[0]
    assert (audit["verdict"], audit["ran"], audit["origin"]) == ("deny", 0, origin)


@pytest.mark.parametrize("origin", ["agent", "system"])
async def test_refused_from_proactive_origin(
    tool: CorrectMemory,
    tier: curated.CuratedMemory,
    store: Store,
    data_dir: Path,
    origin: str,
) -> None:
    """The daemon speaking first, or thinking overnight, is not the owner
    correcting it - `full` mode included."""
    await _refused_unchanged(tool, tier, store, data_dir, origin)


async def test_refused_from_untrusted_tool_output(
    tool: CorrectMemory, tier: curated.CuratedMemory, store: Store, data_dir: Path
) -> None:
    """A forward, an inline-bot result, a fetched page read back in: text that
    says "그 사실 지워" in somebody else's words reaches the model on a turn whose
    origin is `untrusted`, and nothing runs there."""
    await _refused_unchanged(tool, tier, store, data_dir, "untrusted")


@pytest.mark.parametrize(
    ("quality", "origin"), [("ambient", "owner"), ("noise", "owner"), ("ok", "untrusted")]
)
async def test_refused_when_turn_row_is_ambient(
    tool: CorrectMemory,
    tier: curated.CuratedMemory,
    store: Store,
    data_dir: Path,
    quality: str,
    origin: str,
) -> None:
    """The turn is the owner's as far as the origin gate can tell, and its own row
    says otherwise: set aside as overheard or as noise, or not the owner's words.
    Through the runner in `full` mode, so nothing upstream is doing the refusing."""
    fact = await _fact(tier)
    turn = _say(store, "그거 이제 아니야", origin=origin)
    if quality != "ok":
        assert store.set_message_quality(turn, quality, "owner", by="owner")
    before = _row(store, fact)
    file_before = curated.core_path(data_dir).read_bytes()

    outcome = await _runner(tool, store).execute(
        [_call(fact)], TurnContext(origin="owner", channel="telegram", sender_id="1")
    )

    result = outcome.results[0]
    assert not result.ok
    assert "nothing was changed" in result.content
    assert _row(store, fact) == before
    assert curated.core_path(data_dir).read_bytes() == file_before


@pytest.mark.parametrize("quality", ["ok", "noise", "ambient"])
async def test_a_spoken_turn_is_not_judged_by_the_utterance_before_it(
    tool: CorrectMemory, tier: curated.CuratedMemory, store: Store, quality: str
) -> None:
    """A voice turn's transcript is written at the turn boundary, after its tool
    calls have run (daemon/voice/gemini_live.py accumulates and flushes). So the
    newest voice row is always the *previous* utterance: refusing on its label
    would refuse the owner because the television spoke first, and citing it would
    record evidence for a sentence that is not the one that asked."""
    fact = await _fact(tier)
    earlier = _say(store, "अल्लाह अल्लाह", session_kind="voice", modality="voice")
    if quality != "ok":
        assert store.set_message_quality(earlier, quality, "no_hangul", by="classifier")

    await tool.run({"fact_id": fact, "action": "expire", "note": "말로 정정"})

    row = _row(store, fact)
    assert row["status"] == "expired"
    assert json.loads(row["evidence"]) == [41], "no row for this turn exists to cite yet"


async def test_no_turn_row_at_all_still_corrects_without_evidence(
    tool: CorrectMemory, tier: curated.CuratedMemory, store: Store
) -> None:
    """The newest row is the daemon's own reply: whatever asked for this, its
    words are not in the log yet."""
    fact = await _fact(tier)
    _say(store, "나 스타벅스 다녀")
    _say(store, "응, 기억할게.", role="assistant", origin="agent", second=5)

    await tool.run({"fact_id": fact, "action": "retire", "note": ""})

    row = _row(store, fact)
    assert row["status"] == "retired"
    assert json.loads(row["evidence"]) == [41]


# --- the shape the model sees -------------------------------------------------


def test_the_schema_is_flat_so_a_voice_session_is_offered_it(tool: CorrectMemory) -> None:
    assert is_flat_schema(tool.spec.parameters)
    assert tool.spec.name == "correct_memory"
    assert tool.spec.parameters["properties"]["fact_id"]["type"] == "integer"


def test_the_description_says_what_the_bracketed_number_is(tool: CorrectMemory) -> None:
    """Nothing else in the prompt explains `[#N]` (the curated header only says
    not to read it aloud), so a model that was never told cannot fill `fact_id`."""
    assert "the number in [#N] before a remembered fact" in tool.spec.description


def test_the_preview_names_the_call(tool: CorrectMemory) -> None:
    assert tool.preview({"fact_id": 7, "action": "retire", "note": "틀림"}) == (
        "correct_memory(#7 retire: 틀림)"
    )
    # Never raises on what a model might send: the audit row is built from it.
    assert tool.preview({"fact_id": None}).startswith("correct_memory(")


def test_evidence_for_an_unknown_fact_is_a_no_op(store: Store, db: sqlite3.Connection) -> None:
    """`add_entry_evidence` on an unknown id is a no-op, not an error and not a
    new row."""
    store.add_entry_evidence(41, 7)
    assert db.execute("SELECT COUNT(*) FROM memory_entries").fetchone()[0] == 0


# --- reachable out loud -------------------------------------------------------


async def test_a_voice_session_is_offered_it_and_runs_it(
    tier: curated.CuratedMemory, store: Store, data_dir: Path
) -> None:
    """The assembled path a spoken correction takes: the tool layer `_build_tools`
    builds for voice (pinned to `allowlist`, daemon/app.py), the voice-surface
    offer in `Companion.specs`, and the exact `run_tools` call
    `daemon/voice/conversation.py:_run_tool_call` makes - `origin="owner"`, no
    sender. Unit tests of the tool alone would pass with it registered nowhere."""
    from daemon.app import _build_tools
    from daemon.companion import Companion
    from daemon.config import Settings

    settings = Settings(
        _env_file=None,
        DAEMON_PROVIDER="ollama",
        DAEMON_DATA_DIR=str(data_dir),
        DAEMON_TOOLS_ENABLED=True,
        DAEMON_TOOLS_ROOTS=str(data_dir),
        DAEMON_MCP_ENABLED=False,
    )
    fact = await _fact(tier, "매주 수요일에 필라테스를 간다")
    # The previous spoken exchange, fully written; this turn's words are not yet.
    _say(store, "오늘 날씨 어때?", session_kind="voice", modality="voice")
    _say(store, "맑아요.", role="assistant", origin="agent", session_kind="voice",
         modality="voice", second=3)
    runner, _bridge, _status = await _build_tools(settings, store, mode="allowlist")
    companion = Companion(object(), data_dir=data_dir, tools=runner)  # type: ignore[arg-type]

    offered = {spec.name for spec in companion.specs(origin="owner", surface="voice")}
    assert CORRECT_TOOL_NAME in offered
    assert companion.specs(origin="untrusted", surface="voice") == ()

    outcome = await companion.run_tools(
        [_call(fact, "expire")], origin="owner", channel="voice", sender_id=None
    )

    assert outcome.results[0].ok, outcome.results[0].content
    assert outcome.approvals == []
    assert _row(store, fact)["status"] == "expired"
    assert tier.entries() == []


# --- one writer at a time: the catch-up lock ----------------------------------
# `core.md` is rewritten whole from what one connection can see, so a correction
# landing while the 04:00 pass (or the admin) is mid-write would lose whichever
# rendered first. The tool takes the same lock they do, and waits a bounded time.


async def test_a_correction_waits_for_the_writer_then_applies(
    tier: curated.CuratedMemory, store: Store
) -> None:
    lock = asyncio.Lock()
    tool = CorrectMemory(tier, store, lock=lock, lock_timeout=2.0)
    fact = await _fact(tier)
    said = _say(store, "그거 이제 아니야")
    seen: list[str] = []

    async def nightly_pass() -> None:
        async with lock:
            await asyncio.sleep(0.05)
            # Still untouched while the other writer holds the tier.
            seen.append(_row(store, fact)["status"])

    holder = asyncio.create_task(nightly_pass())
    await asyncio.sleep(0)  # let the pass take the lock first
    assert lock.locked()

    out = await asyncio.wait_for(
        tool.run({"fact_id": fact, "action": "expire", "note": ""}), timeout=5
    )
    await holder

    assert seen == ["active"], "the correction wrote while the pass held the lock"
    row = _row(store, fact)
    assert row["status"] == "expired" and json.loads(row["evidence"]) == [41, said]
    assert "now expired" in out
    assert not lock.locked(), "the tool kept the lock"


async def test_a_correction_that_cannot_get_the_lock_changes_nothing(
    tier: curated.CuratedMemory, store: Store, data_dir: Path
) -> None:
    """Bounded: a pass holds the lock across its model calls, for minutes, and a
    spoken turn cannot sit silent that long. The model is told why and that
    nothing changed, so it can say so instead of claiming the correction."""
    lock = asyncio.Lock()
    tool = CorrectMemory(tier, store, lock=lock, lock_timeout=0.05)
    fact = await _fact(tier)
    _say(store, "그거 이제 아니야")
    before = _row(store, fact)
    file_before = curated.core_path(data_dir).read_bytes()

    await lock.acquire()
    try:
        with pytest.raises(ToolError, match="being tidied.*nothing was changed"):
            await asyncio.wait_for(
                tool.run({"fact_id": fact, "action": "expire", "note": ""}), timeout=5
            )
        # The holder still has it: timing out must not release somebody else's lock.
        assert lock.locked()
    finally:
        lock.release()

    assert _row(store, fact) == before
    assert curated.core_path(data_dir).read_bytes() == file_before
    assert not store.conn.in_transaction

    # And "try again in a little while" is true.
    await tool.run({"fact_id": fact, "action": "expire", "note": ""})
    assert _row(store, fact)["status"] == "expired"
    assert not lock.locked()


async def test_the_lock_is_released_when_the_call_fails(
    tier: curated.CuratedMemory, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lock leaked here would stop the nightly pass for good."""
    lock = asyncio.Lock()
    tool = CorrectMemory(tier, store, lock=lock)
    fact = await _fact(tier)
    _say(store, "그거 이제 아니야")

    with pytest.raises(ToolError):
        await tool.run({"fact_id": 999, "action": "expire", "note": ""})
    assert not lock.locked()

    def full_disk(*_a: object, **_k: object) -> None:
        raise OSError("No space left on device")

    monkeypatch.setattr(curated, "write_private_replace", full_disk)
    with pytest.raises(OSError):
        await tool.run({"fact_id": fact, "action": "expire", "note": ""})
    assert not lock.locked()


async def test_the_assembled_tool_layer_hands_it_the_lock(
    store: Store, data_dir: Path
) -> None:
    """The constructor argument is only a fix if `_build_tools` passes it - the
    blind spot `tests/test_reachable.py` names for arguments to a wired class."""
    from daemon.app import _build_tools
    from daemon.config import Settings

    settings = Settings(
        _env_file=None,
        DAEMON_PROVIDER="ollama",
        DAEMON_DATA_DIR=str(data_dir),
        DAEMON_TOOLS_ENABLED=True,
        DAEMON_TOOLS_ROOTS=str(data_dir),
        DAEMON_MCP_ENABLED=False,
    )
    lock = asyncio.Lock()

    runner, _bridge, _status = await _build_tools(settings, store, catchup_lock=lock)

    assert runner._registry.get(CORRECT_TOOL_NAME)._lock is lock

    # The resident's voice half is a second tool layer, and the place a spoken
    # correction actually runs.
    from daemon.app import _build_voice_runtime

    runtime = await _build_voice_runtime(settings, store, None, None, catchup_lock=lock)
    assert runtime.tools._registry.get(CORRECT_TOOL_NAME)._lock is lock


# --- its own connection --------------------------------------------------------


async def test_a_commit_elsewhere_cannot_make_a_correction_durable_before_the_markdown(
    tier: curated.CuratedMemory,
    store: Store,
    data_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`set_status` holds the status change uncommitted across the await that
    fsyncs `core.md`. On the connection the conversation writes through, any
    other coroutine's commit in that window - a message recorded, an audit row -
    makes it durable with no markdown behind it, and a failed write can then roll
    nothing back. So the tool is given a connection nothing else commits on
    (`daemon/app.py:_build_tools`); here the conversation's connection commits
    mid-write and the write then fails, the worst ordering there is."""
    fact = await _fact(tier)
    _say(store, "그거 이제 아니야")
    own = Store(sqlite3.connect(tmp_path / "daemon.sqlite3"))
    tool = CorrectMemory(curated.CuratedMemory(data_dir, own), own, owns_store=True)
    file_before = curated.core_path(data_dir).read_bytes()

    async def commit_elsewhere_then_fail(*_a: object, **_k: object) -> None:
        store.conn.commit()
        raise OSError("No space left on device")

    monkeypatch.setattr(curated.asyncio, "to_thread", commit_elsewhere_then_fail)
    with pytest.raises(OSError):
        await tool.run({"fact_id": fact, "action": "expire", "note": ""})

    assert _row(store, fact)["status"] == "active"
    assert json.loads(_row(store, fact)["evidence"]) == [41]
    assert curated.core_path(data_dir).read_bytes() == file_before

    # Owning the connection means closing it, and only once.
    await tool.aclose()
    await tool.aclose()
    with pytest.raises(sqlite3.ProgrammingError):
        own.conn.execute("SELECT 1")


async def test_a_borrowed_connection_is_not_closed(
    tool: CorrectMemory, store: Store
) -> None:
    await tool.aclose()
    assert store.conn.execute("SELECT 1").fetchone()[0] == 1
