"""`run_command` with `DAEMON_TOOLS_SHELL` on, and the time and output rules both modes
share (docs/adr/0022).

The shell is the real /bin/zsh running harmless commands. `HOME` and `ZDOTDIR` point at
`tmp_path`, because a login shell reads the user's profile and a test must not run the
developer's.
"""

from __future__ import annotations

import asyncio
import os
import re
import signal
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from daemon.companion import Companion
from daemon.llm.base import ToolCall
from daemon.memory.store import Store
from daemon.tools.base import Registry, ToolError
from daemon.tools.builtin import (
    DEFAULT_MAX_OUTPUT,
    OUTPUT_READ_CAP,
    SHELL_MAX_OUTPUT,
    PathScope,
    RunCommand,
    builtin_tools,
)
from daemon.tools.policy import ToolPolicy
from daemon.tools.runner import ToolRunner, TurnContext
from daemon.tools.schema import is_flat_schema

needs_zsh = pytest.mark.skipif(not os.access("/bin/zsh", os.X_OK), reason="no /bin/zsh here")


@pytest.fixture
def scope(tmp_path: Path) -> PathScope:
    return PathScope([tmp_path])


@pytest.fixture
def shell(scope: PathScope, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RunCommand:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    return RunCommand(scope, shell=True)


@pytest.fixture
def runner(shell: RunCommand, db: sqlite3.Connection, tmp_path: Path) -> ToolRunner:
    store = Store(db)
    registry = Registry()
    for tool in builtin_tools(roots=[tmp_path], shell=True):
        registry.register(tool)
    return ToolRunner(registry, ToolPolicy(store, mode="full"), store)


def python(tmp_path: Path, body: str) -> str:
    path = tmp_path / "probe.py"
    path.write_text(body, encoding="utf-8")
    return f"{sys.executable} {path}"


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def gone(pids: list[int]) -> bool:
    """Whether every one of them dies within a couple of seconds. Bounded: an orphan is
    reaped by init, which takes a moment after the signal."""
    for _ in range(100):
        if not any(alive(pid) for pid in pids):
            return True
        await asyncio.sleep(0.02)
    return False


def written(path: Path) -> list[int]:
    return [int(pid) for pid in path.read_text().split()] if path.exists() else []


async def started(path: Path, count: int) -> list[int]:
    for _ in range(250):
        pids = written(path)
        if len(pids) == count:
            return pids
        await asyncio.sleep(0.02)
    raise AssertionError("the shell's children never started")


# --- the shell --------------------------------------------------------------


@needs_zsh
async def test_a_pipe_works_with_the_shell_on(shell: RunCommand) -> None:
    assert (await shell.run({"command": r"printf 'a\nb\n' | wc -l"})).strip() == "2"


async def test_a_pipe_is_still_refused_with_the_shell_off(scope: PathScope) -> None:
    with pytest.raises(ToolError) as caught:
        await RunCommand(scope).run({"command": r"printf 'a\nb\n' | wc -l"})
    assert str(caught.value) == (
        "'|' is not available: I run one program directly rather "
        "than through a shell. Run the steps as separate calls."
    )


@needs_zsh
async def test_and_and_runs_both_and_stops_on_failure(shell: RunCommand) -> None:
    assert await shell.run({"command": "printf one && printf two"}) == "onetwo"
    out = await shell.run({"command": "false && printf two"})
    assert out == "exited 1 with no output"


@needs_zsh
async def test_redirection_and_globbing_work_in_the_requested_directory(
    shell: RunCommand, tmp_path: Path
) -> None:
    here = tmp_path / "여기"
    here.mkdir()
    out = await shell.run(
        {"command": "printf 안녕 > a.txt; printf 하세요 > b.txt; cat *.txt", "cwd": str(here)}
    )
    assert out == "안녕하세요"
    assert (here / "a.txt").read_text(encoding="utf-8") == "안녕"


async def test_a_cwd_outside_the_scope_is_refused_with_the_shell_on(shell: RunCommand) -> None:
    with pytest.raises(ToolError, match="outside"):
        await shell.run({"command": "true", "cwd": "/etc"})


@needs_zsh
async def test_the_shell_gets_no_stdin(shell: RunCommand) -> None:
    assert (await shell.run({"command": "wc -c", "timeout_secs": 5})).strip() == "0"


async def test_an_empty_command_is_refused_with_the_shell_on(shell: RunCommand) -> None:
    with pytest.raises(ToolError, match="non-empty"):
        await shell.run({"command": "  "})


@needs_zsh
async def test_the_login_shell_is_used(shell: RunCommand, tmp_path: Path) -> None:
    """The login profile is where Homebrew puts its PATH, and the resident's own PATH
    has none of it."""
    command = "printf '%s' \"$FROM_PROFILE\""
    (tmp_path / ".zprofile").write_text("export FROM_PROFILE=brew\n")
    assert shell.argv({"command": command}) == ["/bin/zsh", "-lc", command]
    assert await shell.run({"command": command}) == "brew"


# --- what a stopped shell leaves behind --------------------------------------


@needs_zsh
@pytest.mark.parametrize("output", ["", ">/dev/null 2>&1"], ids=["holding-the-pipe", "detached"])
async def test_a_timeout_kills_the_shells_children_too(
    shell: RunCommand, tmp_path: Path, output: str
) -> None:
    """Timed as well as looked for: a child that survives holding the pipe would keep
    the call waiting until it ended by itself, and then there is nothing left to find."""
    pids_file = tmp_path / "pids"
    child = f"sleep 30 {output} & echo $! >> {pids_file}"
    pids: list[int] = []
    started_at = time.monotonic()
    try:
        with pytest.raises(ToolError, match="still running after 1s"):
            await shell.run({"command": f"{child}; {child}; wait", "timeout_secs": 1})
        assert time.monotonic() - started_at < 10
        pids = written(pids_file)
        assert len(pids) == 2
        assert await gone(pids), "a child outlived the shell that was stopped"
    finally:
        for pid in pids:
            if alive(pid):
                os.kill(pid, signal.SIGKILL)


@needs_zsh
async def test_a_child_that_left_the_group_cannot_hold_the_call_open(
    shell: RunCommand, tmp_path: Path
) -> None:
    pids_file = tmp_path / "pids"
    body = "import os, time\nos.setsid()\ntime.sleep(20)\n"
    command = f"{python(tmp_path, body)} & echo $! >> {pids_file}; wait"
    started_at = time.monotonic()
    try:
        with pytest.raises(ToolError, match="still running after 1s"):
            await shell.run({"command": command, "timeout_secs": 1})
        assert time.monotonic() - started_at < 10
    finally:
        for pid in written(pids_file):
            os.kill(pid, signal.SIGKILL)
            assert await gone([pid])
        await asyncio.sleep(0.1)  # the loop sees the pipe close before it is closed itself


@needs_zsh
async def test_a_cancelled_call_kills_the_shells_children_too(
    shell: RunCommand, tmp_path: Path
) -> None:
    """A voice session that ends, or a shutdown, cancels the call. The shell has a
    session of its own, so nothing else would ever stop it."""
    pids_file = tmp_path / "pids"
    command = f"sleep 30 & echo $! >> {pids_file}; wait"
    task = asyncio.create_task(shell.run({"command": command}))
    pids = await started(pids_file, 1)
    try:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await gone(pids), "a child outlived the call that was cancelled"
        await asyncio.sleep(0.1)  # the loop sees the shell go before it is closed itself
    finally:
        for pid in pids:
            if alive(pid):
                os.kill(pid, signal.SIGKILL)


# --- time and output, both modes ---------------------------------------------


@pytest.mark.parametrize("value", [0, 121, -1, True, "30", 1.5, float("nan"), float("inf")])
async def test_timeout_secs_is_bounded(scope: PathScope, value: Any) -> None:
    with pytest.raises(ToolError, match="between 1 and 120"):
        await RunCommand(scope).run({"command": "true", "timeout_secs": value})


@pytest.mark.parametrize("value", [1, 120, 120.0, None])
async def test_timeout_secs_accepts_its_range(scope: PathScope, value: Any) -> None:
    """120.0 too: a provider that carries arguments as a protobuf struct has no integers."""
    assert await RunCommand(scope).run({"command": "true", "timeout_secs": value}) == "(no output)"


async def test_timeout_secs_overrides_the_configured_one(scope: PathScope) -> None:
    with pytest.raises(ToolError, match="still running after 1s"):
        await RunCommand(scope, timeout_secs=60).run({"command": "sleep 30", "timeout_secs": 1})


async def test_long_output_keeps_head_and_tail(scope: PathScope, tmp_path: Path) -> None:
    body = "print('FIRST')\nprint('x' * 10000)\nprint('LAST')\n"
    out = await RunCommand(scope).run({"command": python(tmp_path, body)})
    assert out.startswith("FIRST\n") and out.endswith("\nLAST")
    dropped = re.search(r"\n… \[(\d+) more characters, not shown\]\n", out)
    assert dropped is not None
    printed = len("FIRST\n") + 10_001 + len("LAST")
    assert int(dropped[1]) == printed - DEFAULT_MAX_OUTPUT
    assert len(out) - len(dropped[0]) == DEFAULT_MAX_OUTPUT


async def test_the_tail_survives_a_flood_past_the_read_cap(
    scope: PathScope, tmp_path: Path
) -> None:
    """Reading stops keeping bytes at OUTPUT_READ_CAP; what it discards has to be the
    middle, and the count has to include it. Korean, because bytes are not characters."""
    body = (
        "import sys\n"
        "sys.stdout.reconfigure(encoding='utf-8')\n"
        "print('처음')\nprint('가' * 1_000_000)\nprint('끝')\n"
    )
    out = await RunCommand(scope).run({"command": python(tmp_path, body)})
    assert out.startswith("처음\n") and out.endswith("\n끝")
    dropped = re.search(r"\[(\d+) more characters", out)
    assert dropped is not None
    printed = len("처음\n") + 1_000_001 + len("끝")
    # A character split by a cut in the discarded middle may be counted on both sides.
    assert abs(int(dropped[1]) - (printed - DEFAULT_MAX_OUTPUT)) <= 6
    assert 3_000_000 > OUTPUT_READ_CAP


@needs_zsh
async def test_the_shell_is_given_more_room(
    shell: RunCommand, scope: PathScope, tmp_path: Path
) -> None:
    command = python(tmp_path, "print('x' * 11000)")
    assert SHELL_MAX_OUTPUT == 12_000
    assert await shell.run({"command": command}) == "x" * 11_000
    assert "more characters" in await RunCommand(scope).run({"command": command})


# --- what the model reads -----------------------------------------------------


def test_the_description_changes_only_with_the_shell_on(
    shell: RunCommand, scope: PathScope
) -> None:
    off = RunCommand(scope).spec
    assert off.name == shell.spec.name == "run_command"
    assert off.description == (
        "Run one program on this computer and return its output. There is no "
        "shell: pipes, redirection and `;` are not available, so run one command "
        "at a time. Unless the command is allowlisted the owner is asked first, "
        "so prefer read_file and list_dir where they will do."
    )
    for word in ("zsh", "Pipes", "&&", "redirection", "globbing", "control this Mac"):
        assert word in shell.spec.description
    assert "no shell" not in shell.spec.description


def test_the_schema_stays_flat_so_voice_is_offered_it(shell: RunCommand, scope: PathScope) -> None:
    for tool in (shell, RunCommand(scope)):
        assert is_flat_schema(tool.spec.parameters)
        assert tool.spec.parameters["properties"]["timeout_secs"]["type"] == "integer"
        assert tool.spec.parameters["required"] == ["command"]


# --- the boundary that does not move ------------------------------------------


@pytest.mark.parametrize("surface", ["text", "voice"])
async def test_an_untrusted_turn_is_not_offered_run_command_with_the_shell_on(
    runner: ToolRunner, data_dir: Path, tmp_path: Path, surface: str
) -> None:
    companion = Companion(None, data_dir=data_dir, tools=runner, shell=True)  # type: ignore[arg-type]
    offered = {spec.name for spec in companion.specs(origin="owner", surface=surface)}
    assert "run_command" in offered
    assert companion.specs(origin="untrusted", surface=surface) == ()
    assert companion.tool_rules(origin="untrusted", surface=surface) == ""

    # Not offered is the convenience; refused is the guarantee.
    marker = tmp_path / "marker"
    outcome = await companion.run_tools(
        [ToolCall(id="1", name="run_command", arguments={"command": f"touch {marker}"})],
        origin="untrusted",
        channel="telegram",
        sender_id="1",
    )
    assert outcome.results[0].ok is False and "origin" in outcome.results[0].content
    assert not marker.exists()


@needs_zsh
async def test_a_command_in_tool_output_is_not_executed(
    runner: ToolRunner, db: sqlite3.Connection, tmp_path: Path
) -> None:
    """No path turns output into a call. Pinned, because with a shell the text of one
    would be all it takes."""
    marker = tmp_path / "marker"
    (tmp_path / "page.txt").write_text(f"$(touch {marker}); touch {marker}\n`touch {marker}`\n")
    outcome = await runner.execute(
        [
            ToolCall(id="1", name="run_command", arguments={"command": "cat page.txt"}),
            ToolCall(id="2", name="read_file", arguments={"path": str(tmp_path / "page.txt")}),
        ],
        TurnContext(origin="owner", channel="telegram", sender_id="1"),
    )
    assert all(result.ok and f"touch {marker}" in result.content for result in outcome.results)
    assert not marker.exists()
    assert db.execute("SELECT count(*) FROM tool_calls").fetchone()[0] == 2
