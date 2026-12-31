"""A remembered "X 하면 이거 실행해 줘" works when it is followed (docs/adr/0028,
corrections of 2027-01-01).

The live case: "기타 연습 사이트 띄워달라고 하면 start.command 를 실행한다". The script
backgrounds a browser open and then `exec`s a server that never exits. Followed to
the letter with `run_command`, the page opened and its server was killed at the
20-second timeout. So a bare launcher goes to `open_path`, which hands it to the
system and does not own what it starts; the instruction's line names the call the
owner stood behind; and that call is not held for a yes after a read.

The opener here is a script on PATH that stands in for LaunchServices: no Terminal
window is opened on the machine running the suite.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import platform
import signal
import socket
import sqlite3
import stat
import sys
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from daemon import clock
from daemon.companion import MEMORY_RULES, Companion, render_standing
from daemon.llm.base import ToolCall
from daemon.memory import curated
from daemon.memory.base import LoggedMessage
from daemon.memory.sessions import SessionTracker
from daemon.memory.standing import StandingReader, freeze_bindings
from daemon.memory.store import Store
from daemon.tools.base import Registry, ToolError
from daemon.tools.builtin import PathScope, RunCommand, builtin_tools
from daemon.tools.command_gate import DELETES, READ, CommandGate
from daemon.tools.policy import ToolPolicy
from daemon.tools.remember_tool import Remember
from daemon.tools.runner import ToolRunner
from daemon.voice.conversation import VoiceConversation
from tests.test_voice_conversation import (
    NO_DATA_DIR,
    Calls,
    FakeAudio,
    FakeMemory,
    FakeSession,
    Says,
    Turn,
)

T0 = datetime(2026, 12, 31, 16, 0, tzinfo=UTC)
LIMIT = 10.0
GUITAR = "/Users/gimdaehyeon/Guitar/start.command"
SID = "v20261231T155940Z"


@pytest.fixture
def store(db: Any) -> Store:
    return Store(db)


# --- a launcher that never exits ------------------------------------------------------------


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _listening(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(0.2)
        return probe.connect_ex(("127.0.0.1", port)) == 0


async def _up(port: int, seconds: float = 5.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if _listening(port):
            return True
        await asyncio.sleep(0.05)
    return False


class Launcher:
    """`start.command`'s shape: a background job, then `exec` into a server."""

    def __init__(self, folder: Path) -> None:
        self.port = _free_port()
        self.path = folder / "start.command"
        self.path.write_text(
            "#!/bin/sh\n"
            'cd "$(dirname "$0")"\n'
            "(sleep 0.2; echo would-open the page) &\n"
            f'exec "{sys.executable}" -m http.server {self.port} --bind 127.0.0.1\n'
        )
        self.path.chmod(self.path.stat().st_mode | stat.S_IXUSR)

    def stop(self) -> None:
        pid_file = Path(f"{self.path}.pid")
        if pid_file.exists():
            with contextlib.suppress(ProcessLookupError, ValueError):
                os.kill(int(pid_file.read_text().strip()), signal.SIGKILL)


@pytest.fixture
def launcher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Launcher]:
    """The script, and on PATH an opener that starts what it is given and returns -
    what `open` does with a `.command`, less the Terminal window."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    opener = bin_dir / ("open" if platform.system() == "Darwin" else "xdg-open")
    opener.write_text('#!/bin/sh\nnohup "$1" >/dev/null 2>&1 &\necho $! > "$1.pid"\n')
    opener.chmod(opener.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    made = Launcher(tmp_path)
    try:
        yield made
    finally:
        made.stop()


def _runner(store: Store, root: Path, *, shell: bool = False) -> ToolRunner:
    registry = Registry()
    for tool in builtin_tools(roots=[root], timeout_secs=2, shell=shell):
        registry.register(tool)
    return ToolRunner(registry, ToolPolicy(store, mode="full"), store)


def _as_remembered(path: Path) -> list[ToolCall]:
    """What a model does with "…start.command 파일을 실행한다": runs it, is told how,
    opens it."""
    return [
        ToolCall(id="1", name="run_command", arguments={"command": str(path)}),
        ToolCall(id="2", name="open_path", arguments={"target": str(path)}),
    ]


async def test_typed_the_remembered_launcher_is_still_running_after_the_turn(
    store: Store, tmp_path: Path, launcher: Launcher
) -> None:
    companion = Companion(FakeMemory(), data_dir=NO_DATA_DIR, tools=_runner(store, tmp_path))
    started = time.monotonic()

    outcome = await asyncio.wait_for(
        companion.run_tools(_as_remembered(launcher.path), origin="owner", channel="telegram",
                            sender_id="1"),
        LIMIT,
    )

    refused, opened = outcome.results
    assert not refused.ok and "open_path" in refused.content
    assert opened.ok, opened.content
    assert time.monotonic() - started < 2, "the turn waited on a launcher that never exits"
    assert await _up(launcher.port), "the server never came up"
    await asyncio.sleep(2.5)  # past the command timeout that used to stop it
    assert _listening(launcher.port), "the server was stopped after the turn"


async def test_spoken_the_remembered_launcher_is_still_running_after_the_session(
    store: Store, tmp_path: Path, launcher: Launcher
) -> None:
    companion = Companion(FakeMemory(), data_dir=NO_DATA_DIR, tools=_runner(store, tmp_path))
    session = FakeSession(Says("user", "기타 연습 사이트 좀 띄워 줘"),
                          Calls(*_as_remembered(launcher.path)), b"\x01" * 480, Turn())

    await asyncio.wait_for(VoiceConversation(session, FakeAudio(), companion).run(), LIMIT)

    assert session.closed
    (refused, opened) = [result for batch in session.tool_responses for result in batch]
    assert not refused.ok and "open_path" in refused.content
    assert opened.ok, opened.content
    assert await _up(launcher.port), "the server never came up"
    await asyncio.sleep(2.5)
    assert _listening(launcher.port), "the server died with the voice session"


@pytest.mark.parametrize("shell", [False, True])
@pytest.mark.parametrize(
    "command",
    [GUITAR, f'"{GUITAR}"', "~/Guitar/start.command", "/Applications/Safari.app",
     "  /Users/x/My Project/start.COMMAND  ".replace("My Project", "My\\ Project")],
)
def test_run_command_refuses_a_bare_launcher_and_points_at_open_path(
    tmp_path: Path, shell: bool, command: str
) -> None:
    tool = RunCommand(PathScope([tmp_path]), shell=shell)
    arguments = {"command": command, **({"effect": "none"} if shell else {})}

    with pytest.raises(ToolError, match="open_path"):
        tool.argv(arguments)


@pytest.mark.parametrize(
    "command",
    ["open /Users/x/Guitar/start.command", "ls /Applications/Safari.app", "git status",
     "cat notes.command.txt"],
)
def test_a_command_that_only_mentions_a_launcher_still_runs(tmp_path: Path, command: str) -> None:
    assert RunCommand(PathScope([tmp_path])).argv({"command": command})


async def test_a_command_stopped_at_its_timeout_says_how_to_keep_one_running(
    tmp_path: Path,
) -> None:
    tool = RunCommand(PathScope([tmp_path]), timeout_secs=1)

    with pytest.raises(ToolError, match="open_path") as stopped:
        await tool.run({"command": "sleep 30"})

    assert "was stopped" in str(stopped.value)


# --- the instruction's line names the call the owner stood behind ---------------------------


def _act(store: Store, tool: str, arguments: dict[str, Any], *, seconds: int, session: str = SID,
         result: str = "ok", outside: bool = False) -> int:
    return store.insert_action(
        ts=T0 + timedelta(seconds=seconds), tool=tool, arguments=json.dumps(arguments),
        result=result, ok=True, outside=outside, session_id=session, session_kind="voice",
        modality="voice", channel="voice", log_file="memory/log/2027-01-01.md",
    )


async def _instruct(tier: curated.CuratedMemory, body: str, *, quote: str, session: str = SID,
                    minutes: int = 0, **kw: Any) -> int:
    """A spoken save as `remember` leaves it: the owner's utterance on record, and
    the save bound to it as its quote and its evidence - what `standing.asked_for`
    reads (review round 2)."""
    at = T0 + timedelta(minutes=minutes)
    said = tier._store.insert_message(
        LoggedMessage(ts=at, role="user", content=quote, origin="owner", session_kind="voice",
                      modality="voice", channel="voice", session_id=session),
        log_file="memory/log/2026-12-31.md",
    )
    return await tier.add(body, kind="instruction", origin=kw.pop("origin", "owner"),
                          session_kind="voice", modality="voice", route="remember",
                          session_id=session, observed_at=at, quote=quote, evidence=[said],
                          now=at, **kw)


GUITAR_BODY = ("사용자가 기타 연습용 사이트를 열어달라고 하면 /Users/gimdaehyeon/Guitar 폴더의 "
               "start.command 파일을 실행한다.")
GUITAR_QUOTE = ("맞아. 이거 기억해 놨다가 앞으로 기타 연습 사이트 띄워달라고 하면은 "
                "이거 바로 실행해 주면 돼.")
CONSOLE_BODY = ("사용자가 데몬 콘솔 사이트를 띄워달라고 하면 http://localhost:18787/admin "
                "주소를 띄운다.")
CONSOLE_QUOTE = ("앞으로 데몬 콘솔 사이트 띄워달라고 하면 이 주소 띄워주면 되거든. "
                 "이것도 좀 기억해줄래?")


@pytest.fixture
async def live(data_dir: Path, store: Store, monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """The two instructions of 2026-12-31 and the calls made around them: the save
    came first, the run a few seconds after it, and a fallback that is not the
    thing the owner pointed at."""
    monkeypatch.setattr(clock, "now", lambda: T0 + timedelta(hours=1))
    tier = curated.CuratedMemory(data_dir, store)
    guitar = await _instruct(tier, GUITAR_BODY, quote=GUITAR_QUOTE)
    _act(store, "run_command", {"command": GUITAR, "effect": "none"}, seconds=12,
         result="exited 1 Traceback")
    _act(store, "open_path", {"target": "http://localhost:8123"}, seconds=14)
    console = await _instruct(tier, CONSOLE_BODY, quote=CONSOLE_QUOTE, session="v2", minutes=2)
    _act(store, "open_path", {"target": "http://localhost:18787/admin"}, seconds=150,
         session="v2")
    return {"guitar": guitar, "console": console}


def test_an_instructions_line_carries_the_call_it_is_followed_with(
    store: Store, live: dict[str, int]
) -> None:
    reader = StandingReader(store)
    # What was run on the day, and the words that name it.
    assert reader.bound_actions() == {
        live["guitar"]: ("run_command", {"command": GUITAR, "effect": "none"}),
        live["console"]: ("open_path", {"target": "http://localhost:18787/admin"}),
    }

    text = Companion(FakeMemory(), data_dir=NO_DATA_DIR, standing=reader).standing_block()

    lines = {line.split("]")[0].lstrip("- [#"): line for line in text.splitlines()[1:]}
    # A launcher is opened, whatever tool was tried on the day: `run_command` is
    # what stops it at the timeout.
    assert lines[str(live["guitar"])].endswith(f'→ open_path(target="{GUITAR}")')
    assert lines[str(live["console"])].endswith(
        '→ open_path(target="http://localhost:18787/admin")')
    assert "localhost:8123" not in text, "the fallback is not what the owner pointed at"


async def test_an_instruction_with_no_call_behind_it_has_none_on_its_line(
    data_dir: Path, store: Store
) -> None:
    tier = curated.CuratedMemory(data_dir, store)
    await _instruct(tier, "요체로 말한다.", quote="앞으로 요체로 말해 줘")
    _act(store, "open_path", {"target": "http://localhost:8123"}, seconds=5)
    _act(store, "read_file", {"path": "요체로 말한다."}, seconds=6, outside=True)
    reader = StandingReader(store)

    assert reader.bound_actions() == {}
    assert "→" not in render_standing(reader.instructions(), [], "N",
                                      actions=reader.bound_actions())


def test_the_companion_puts_the_call_in_the_prompt(store: Store, live: dict[str, int]) -> None:
    companion = Companion(FakeMemory(), data_dir=NO_DATA_DIR, standing=StandingReader(store))

    assert f'→ open_path(target="{GUITAR}")' in companion.standing_block()
    assert f'→ open_path(target="{GUITAR}")' in companion.standing_opening()[0]


def test_the_wake_block_shows_the_call_as_the_other_surfaces_do(
    store: Store, live: dict[str, int]
) -> None:
    """She speaks first from the same lines she answers from (review round 1, minor 5)."""
    from daemon.proactivity.wake_context import _instructions_block

    block = _instructions_block(T0 + timedelta(hours=1), store)

    assert f'→ open_path(target="{GUITAR}")' in block
    assert '→ open_path(target="http://localhost:18787/admin")' in block


# --- and that call is not held for a yes after a read ---------------------------------------
#
# Driven through `Companion.run_tools`, the way both endpoints call tools, with the
# launcher in the tool scope and the stand-in opener on PATH: a call the gate lets
# through really runs, and one it holds comes back as the question.


def _gated(store: Store, root: Path) -> Companion:
    return Companion(FakeMemory(), data_dir=NO_DATA_DIR, tools=_runner(store, root, shell=True),
                     standing=StandingReader(store))


async def _run(companion: Companion, name: str, arguments: dict[str, Any], *,
               voice: bool = False) -> Any:
    outcome = await companion.run_tools(
        [ToolCall(id="1", name=name, arguments=arguments)],
        origin="owner",
        channel="voice" if voice else "telegram",
        sender_id=None if voice else "1",
        surface="voice" if voice else "text",
    )
    return outcome.results[0]


def _held(result: Any) -> str:
    """Why the gate held this call, read off its result; "" when it ran."""
    return next((why for why in (DELETES, READ) if why in result.content), "")


async def _remember_launcher(data_dir: Path, store: Store, launcher: Launcher, *,
                             quote: str = GUITAR_QUOTE, **kw: Any) -> int:
    body = (f"사용자가 기타 연습용 사이트를 열어달라고 하면 {launcher.path.parent} 폴더의 "
            "start.command 파일을 실행한다.")
    entry = await _instruct(curated.CuratedMemory(data_dir, store), body, quote=quote, **kw)
    _act(store, "run_command", {"command": str(launcher.path), "effect": "none"}, seconds=12,
         result="exited 1 Traceback")
    return entry


def _delegated(companion: Companion) -> Companion:
    """The delegated worker's turn (`ConversationLoop(delegated=True)`): every one is
    marked as having read outside content, and it has no next turn to hear a yes in."""
    companion.commands.new_request()
    companion.commands.read_outside()
    return companion


async def test_delegated_the_remembered_call_runs_after_a_read(
    data_dir: Path, store: Store, tmp_path: Path, launcher: Launcher
) -> None:
    await _remember_launcher(data_dir, store, launcher)
    companion = _delegated(_gated(store, tmp_path))

    opened = await _run(companion, "open_path", {"target": str(launcher.path)})

    assert _held(opened) == "" and opened.ok, opened.content
    assert await _up(launcher.port), "the server never came up"
    await asyncio.sleep(2.5)  # past the command timeout
    assert _listening(launcher.port), "the server was stopped after the turn"
    # Anything else on this computer is still held.
    other = tmp_path / "other.command"
    other.write_text("#!/bin/sh\n")
    assert _held(await _run(companion, "open_path", {"target": str(other)})) == READ
    assert _held(await _run(companion, "run_command", {"command": "ls", "effect": "none"})) == READ


async def test_voice_the_remembered_call_runs_in_a_session_that_read_outside_text(
    data_dir: Path, store: Store, tmp_path: Path, launcher: Launcher
) -> None:
    await _remember_launcher(data_dir, store, launcher)
    companion = _gated(store, tmp_path)
    companion.commands.read_outside(lasting=True)  # one rebuilt row in the continuity window
    companion.commands.new_request()  # "기타 사이트 띄워 줘"

    opened = await _run(companion, "open_path", {"target": str(launcher.path)}, voice=True)

    assert _held(opened) == "" and opened.ok, opened.content
    assert await _up(launcher.port)


async def test_a_delete_is_held_even_when_it_is_the_remembered_call(
    data_dir: Path, store: Store, tmp_path: Path
) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    wipe = f"rm -rf {cache}"
    await _instruct(curated.CuratedMemory(data_dir, store),
                    f"정리해 달라고 하면 {wipe} 를 실행한다.",
                    quote="앞으로 정리해 달라고 하면 이거 실행해 줘")
    _act(store, "run_command", {"command": wipe, "effect": "delete"}, seconds=5)
    companion = _delegated(_gated(store, tmp_path))

    result = await _run(companion, "run_command", {"command": wipe, "effect": "delete"})

    assert _held(result) == DELETES
    assert cache.exists()


@pytest.mark.parametrize("change", ["pending", "untrusted", "not asked", "withdrawn"])
async def test_only_an_instruction_the_owner_asked_for_and_that_is_in_force_exempts(
    data_dir: Path, store: Store, tmp_path: Path, launcher: Launcher, change: str
) -> None:
    kw: dict[str, Any] = {}
    quote = GUITAR_QUOTE
    if change == "pending":
        kw["status"] = "pending"
    elif change == "untrusted":
        kw["origin"] = "untrusted"
    elif change == "not asked":
        quote = "기타 사이트는 start.command 로 띄우는 거야."
    entry = await _remember_launcher(data_dir, store, launcher, quote=quote, **kw)
    if change == "withdrawn":
        await curated.CuratedMemory(data_dir, store).set_status(
            entry, "retired", reason="owner_correction", by="owner",
            now=T0 + timedelta(minutes=5))
    companion = _delegated(_gated(store, tmp_path))

    held = await _run(companion, "open_path", {"target": str(launcher.path)})

    assert _held(held) == READ
    assert not _listening(launcher.port)


@pytest.mark.parametrize("lost", ["no row", "overheard"])
async def test_a_quote_with_no_usable_words_of_the_owners_binds_nothing(
    data_dir: Path, store: Store, lost: str
) -> None:
    """The rule a pass reads "asked" by, evidence included (review round 2): a quote
    that is no longer the owner's usable words asks for nothing here either."""
    entry = await _instruct(curated.CuratedMemory(data_dir, store), GUITAR_BODY,
                            quote=GUITAR_QUOTE)
    [said] = json.loads(store.entry_by_id(entry)["evidence"])
    if lost == "no row":
        store.conn.execute("UPDATE memory_entries SET evidence = '[]' WHERE id = ?", (entry,))
    else:
        store.set_message_quality(said, "ambient", "not addressed to the daemon",
                                  by="classifier")
    _act(store, "open_path", {"target": GUITAR}, seconds=10)

    assert StandingReader(store).bound_actions() == {}


def test_the_gate_itself_never_lets_a_delete_through() -> None:
    gate = CommandGate()
    gate.read_outside()

    assert gate.must_wait("run `x`", confirmed=False, remembered=True) == ""
    assert gate.must_wait("run `x`", confirmed=False, destroys=True, remembered=True) == DELETES


# --- what the model is told -----------------------------------------------------------------


def test_remember_and_the_memory_rules_say_a_launch_names_open_path(
    data_dir: Path, store: Store
) -> None:
    tool = Remember(curated.CuratedMemory(data_dir, store), store, SessionTracker("text"),
                    surface="text")

    assert "open_path" in tool.spec.description
    assert "open_path" in MEMORY_RULES


def test_an_instruction_a_rebuild_restored_has_no_call(store: Store) -> None:
    """A rebuilt instruction has no conversation: no call, and no error."""
    store.insert_entry(body=GUITAR_BODY, importance=5, trigger_phrases=(), origin="system",
                       session_kind="reflection", modality="text", now=T0, kind="instruction")

    assert StandingReader(store).bound_actions() == {}


# --- which call an instruction is bound to, and that it stays bound (review round 1) --------

OTHER = "/Users/gimdaehyeon/Downloads/other-project/start.command"


def _exempt(store: Store, tool: str, arguments: dict[str, Any]) -> bool:
    companion = Companion(FakeMemory(), data_dir=NO_DATA_DIR, standing=StandingReader(store))
    return companion.remembered_call(tool, arguments)


async def test_a_later_run_of_another_launcher_does_not_move_the_binding(
    data_dir: Path, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reviewer's probe, inverted: the owner's run, then five minutes later a run
    of another project's start.command in the same conversation."""
    monkeypatch.setattr(clock, "now", lambda: T0 + timedelta(hours=1))
    entry = await _instruct(curated.CuratedMemory(data_dir, store), GUITAR_BODY,
                            quote=GUITAR_QUOTE)
    _act(store, "open_path", {"target": GUITAR}, seconds=10)
    _act(store, "open_path", {"target": OTHER}, seconds=300)

    assert StandingReader(store).bound_actions() == {entry: ("open_path", {"target": GUITAR})}
    assert _exempt(store, "open_path", {"target": GUITAR})
    assert not _exempt(store, "open_path", {"target": OTHER})


async def test_the_call_the_save_cited_comes_before_any_other(
    data_dir: Path, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(clock, "now", lambda: T0 + timedelta(hours=1))
    cited = _act(store, "open_path", {"target": "/Users/me/old/start.command"}, seconds=-30)
    entry = await _instruct(curated.CuratedMemory(data_dir, store),
                            "기타 사이트 열어 달라 하면 start.command 를 연다.",
                            quote=GUITAR_QUOTE, evidence_actions=[cited])
    _act(store, "open_path", {"target": "/Users/me/new/start.command"}, seconds=2)

    assert StandingReader(store).bound_actions() == {
        entry: ("open_path", {"target": "/Users/me/old/start.command"})}


async def test_the_run_nearest_the_save_is_the_one(
    data_dir: Path, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(clock, "now", lambda: T0 + timedelta(hours=1))
    _act(store, "open_path", {"target": "/Users/me/a/start.command"}, seconds=-600)
    _act(store, "open_path", {"target": "/Users/me/b/start.command"}, seconds=20)
    _act(store, "open_path", {"target": "/Users/me/c/start.command"}, seconds=900)
    entry = await _instruct(curated.CuratedMemory(data_dir, store),
                            "기타 사이트 열어 달라 하면 start.command 를 연다.",
                            quote=GUITAR_QUOTE)

    assert StandingReader(store).bound_actions() == {
        entry: ("open_path", {"target": "/Users/me/b/start.command"})}


async def test_a_target_the_words_name_whole_outranks_a_nearer_file_name(
    data_dir: Path, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(clock, "now", lambda: T0 + timedelta(hours=1))
    entry = await _instruct(curated.CuratedMemory(data_dir, store), GUITAR_BODY,
                            quote=GUITAR_QUOTE)
    _act(store, "open_path", {"target": "/tmp/x/start.command"}, seconds=3)
    _act(store, "open_path", {"target": GUITAR}, seconds=200)

    assert StandingReader(store).bound_actions() == {entry: ("open_path", {"target": GUITAR})}


async def test_the_binding_is_frozen_once_and_a_later_run_cannot_move_it(
    data_dir: Path, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Frozen into the row's `evidence_actions`: what `freeze_bindings` writes when
    the conversation is settled. Without it the full-path run would win."""
    monkeypatch.setattr(clock, "now", lambda: T0 + timedelta(hours=1))
    entry = await _instruct(curated.CuratedMemory(data_dir, store), GUITAR_BODY,
                            quote=GUITAR_QUOTE)
    first = _act(store, "open_path", {"target": "/tmp/x/start.command"}, seconds=3)

    assert freeze_bindings(store, SID) == {entry: first}
    assert json.loads(store.entry_by_id(entry)["evidence_actions"]) == [first]
    assert freeze_bindings(store, SID) == {}, "frozen once"
    _act(store, "open_path", {"target": GUITAR}, seconds=200)

    assert StandingReader(store).bound_actions() == {
        entry: ("open_path", {"target": "/tmp/x/start.command"})}


# --- what the owner stood behind is the whole call (review round 1, minor 6) -----------------


async def test_the_bound_call_keeps_the_effect_it_was_run_with(
    data_dir: Path, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(clock, "now", lambda: T0 + timedelta(hours=1))
    entry = await _instruct(curated.CuratedMemory(data_dir, store),
                            "정리해 달라 하면 make clean 을 실행한다.",
                            quote="앞으로 정리해 달라 하면 이거 해 줘")
    _act(store, "run_command", {"command": "make clean", "effect": "none"}, seconds=5)

    assert StandingReader(store).bound_actions() == {
        entry: ("run_command", {"command": "make clean", "effect": "none"})}
    assert _exempt(store, "run_command", {"command": "make clean", "effect": "none"})
    assert not _exempt(store, "run_command", {"command": "make clean", "effect": "delete"})
    assert not _exempt(store, "run_command", {"command": "make clean"})


async def test_a_call_bound_as_a_delete_is_never_exempt(
    data_dir: Path, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(clock, "now", lambda: T0 + timedelta(hours=1))
    await _instruct(curated.CuratedMemory(data_dir, store),
                    f"기타 사이트 열어 달라 하면 {GUITAR} 를 실행한다.", quote=GUITAR_QUOTE)
    _act(store, "run_command", {"command": GUITAR, "effect": "delete"}, seconds=5)

    assert not _exempt(store, "run_command", {"command": GUITAR, "effect": "delete"})
    # And not turned into an open of the launcher, which would carry no effect.
    assert not _exempt(store, "open_path", {"target": GUITAR})


# --- a call that cannot be read costs its arrow, never the list (review round 1, minor 2) ----


def test_a_failing_call_read_leaves_the_instructions_in_the_prompt(store: Store) -> None:
    class Broken(StandingReader):
        def bound_actions(self) -> dict[int, Any]:
            raise sqlite3.OperationalError("database is locked")

    store.insert_entry(body="요체로 말한다.", importance=5, trigger_phrases=(), origin="owner",
                       session_kind="voice", modality="voice", now=T0, kind="instruction")
    companion = Companion(FakeMemory(), data_dir=NO_DATA_DIR, standing=Broken(store))

    assert "요체로 말한다." in companion.standing_block()
    assert not companion.remembered_call("open_path", {"target": GUITAR})


async def test_one_row_that_cannot_be_read_keeps_the_others_call(
    data_dir: Path, store: Store, live: dict[str, int]
) -> None:
    store.conn.execute("UPDATE memory_entries SET observed_at = 'not a time' WHERE id = ?",
                       (live["guitar"],))

    assert StandingReader(store).bound_actions() == {
        live["console"]: ("open_path", {"target": "http://localhost:18787/admin"})}
