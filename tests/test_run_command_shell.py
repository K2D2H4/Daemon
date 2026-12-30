"""`run_command` with `DAEMON_TOOLS_SHELL` on, and the time and output rules both modes
share (docs/adr/0024).

The shell is the platform's real one (zsh on a Mac, bash elsewhere, so CI runs this too)
with harmless commands. `HOME` and `ZDOTDIR` point at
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
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from daemon import app as app_module
from daemon import cli
from daemon.companion import Companion
from daemon.config import ENV_FILE_KEYS, Settings
from daemon.llm.base import ToolCall
from daemon.memory.store import Store
from daemon.tools.base import Registry, ToolError
from daemon.tools.builtin import (
    DEFAULT_MAX_OUTPUT,
    OUTPUT_READ_CAP,
    SHELL,
    SHELL_MAX_OUTPUT,
    PathScope,
    RunCommand,
    builtin_tools,
)
from daemon.tools.policy import ToolPolicy
from daemon.tools.runner import ToolRunner, TurnContext
from daemon.tools.schema import is_flat_schema

needs_shell = pytest.mark.skipif(not os.access(SHELL, os.X_OK), reason=f"no {SHELL} here")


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


@needs_shell
async def test_a_pipe_works_with_the_shell_on(shell: RunCommand) -> None:
    out = await shell.run({"effect": "none", "command": r"printf 'a\nb\n' | wc -l"})
    assert out.strip() == "2"


async def test_a_pipe_is_still_refused_with_the_shell_off(scope: PathScope) -> None:
    with pytest.raises(ToolError) as caught:
        await RunCommand(scope).run({"command": r"printf 'a\nb\n' | wc -l"})
    assert str(caught.value) == (
        "'|' is not available: I run one program directly rather "
        "than through a shell. Run the steps as separate calls."
    )


@needs_shell
async def test_and_and_runs_both_and_stops_on_failure(shell: RunCommand) -> None:
    assert await shell.run({"effect": "none", "command": "printf one && printf two"}) == "onetwo"
    out = await shell.run({"effect": "none", "command": "false && printf two"})
    assert out == "exited 1 with no output"


@needs_shell
async def test_redirection_and_globbing_work_in_the_requested_directory(
    shell: RunCommand, tmp_path: Path
) -> None:
    here = tmp_path / "여기"
    here.mkdir()
    out = await shell.run(
        {
            "effect": "none",
            "command": "printf 안녕 > a.txt; printf 하세요 > b.txt; cat *.txt",
            "cwd": str(here),
        }
    )
    assert out == "안녕하세요"
    assert (here / "a.txt").read_text(encoding="utf-8") == "안녕"


async def test_a_cwd_outside_the_scope_is_refused_with_the_shell_on(shell: RunCommand) -> None:
    with pytest.raises(ToolError, match="outside"):
        await shell.run({"effect": "none", "command": "true", "cwd": "/etc"})


@needs_shell
async def test_the_shell_gets_no_stdin(shell: RunCommand) -> None:
    out = await shell.run({"effect": "none", "command": "wc -c", "timeout_secs": 5})
    assert out.strip() == "0"


async def test_an_empty_command_is_refused_with_the_shell_on(shell: RunCommand) -> None:
    with pytest.raises(ToolError, match="non-empty"):
        await shell.run({"effect": "none", "command": "  "})


@needs_shell
async def test_the_login_shell_is_used(shell: RunCommand, tmp_path: Path) -> None:
    """The login profile is where Homebrew puts its PATH, and the resident's own PATH
    has none of it."""
    command = "printf '%s' \"$FROM_PROFILE\""
    for profile in (".zprofile", ".bash_profile"):
        (tmp_path / profile).write_text("export FROM_PROFILE=brew\n")
    assert shell.argv({"effect": "none", "command": command}) == [SHELL, "-lc", command]
    assert await shell.run({"effect": "none", "command": command}) == "brew"


def test_the_shell_is_zsh_on_a_mac_and_bash_elsewhere() -> None:
    assert SHELL == ("/bin/zsh" if sys.platform == "darwin" else "/bin/bash")


@pytest.fixture
def env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A `.env` in the working directory, and an environment put back afterwards."""
    monkeypatch.chdir(tmp_path)
    for name in ("FROM_ENV_FILE_API_KEY", "ALREADY_EXPORTED"):
        monkeypatch.setenv(name, "placeholder")
        monkeypatch.delenv(name)
    before = set(ENV_FILE_KEYS)
    path = tmp_path / ".env"
    path.write_text("FROM_ENV_FILE_API_KEY=fake-key\nALREADY_EXPORTED=from-file\n")
    yield path
    ENV_FILE_KEYS.clear()
    ENV_FILE_KEYS.update(before)


@needs_shell
@pytest.mark.parametrize("shell_on", [True, False])
async def test_a_key_loaded_from_the_env_file_is_not_given_to_a_command(
    env_file: Path, db: sqlite3.Connection, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, shell_on: bool,
) -> None:
    """Through the real loader and the real `_build_tools`: the set of names is known in
    cli.py and used in the tool, and what is between them is the part that can be lost."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    monkeypatch.setenv("ALREADY_EXPORTED", "from-the-owner")
    cli._load_env_secrets()
    assert os.environ["FROM_ENV_FILE_API_KEY"] == "fake-key"

    settings = Settings(
        _env_file=None,
        DAEMON_PROVIDER="ollama",
        DAEMON_OLLAMA_MODEL="gemma3:4b",
        DAEMON_DATA_DIR=str(tmp_path),
        DAEMON_TOOLS_ROOTS=str(tmp_path),
        DAEMON_MCP_ENABLED="false",
        DAEMON_TOOLS_SHELL=str(shell_on),
    )
    built, _bridge, _status = await app_module._build_tools(settings, Store(db))
    outcome = await built.execute(
        [ToolCall(id="1", name="run_command", arguments={"effect": "none", "command": "env"})],
        TurnContext(origin="owner", channel="telegram", sender_id="1"),
    )
    printed = outcome.results[0].content
    assert "FROM_ENV_FILE_API_KEY" not in printed
    # Exported before the daemon started, so it is the owner's and not the file's.
    assert "ALREADY_EXPORTED=from-the-owner" in printed
    assert "PATH=" in printed


# --- what a stopped shell leaves behind --------------------------------------


@needs_shell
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
            await shell.run(
                {"effect": "none", "command": f"{child}; {child}; wait", "timeout_secs": 1}
            )
        assert time.monotonic() - started_at < 10
        pids = written(pids_file)
        assert len(pids) == 2
        assert await gone(pids), "a child outlived the shell that was stopped"
    finally:
        for pid in pids:
            if alive(pid):
                os.kill(pid, signal.SIGKILL)


@needs_shell
async def test_a_child_that_left_the_group_cannot_hold_the_call_open(
    shell: RunCommand, tmp_path: Path
) -> None:
    pids_file = tmp_path / "pids"
    body = "import os, time\nos.setsid()\ntime.sleep(20)\n"
    command = f"{python(tmp_path, body)} & echo $! >> {pids_file}; wait"
    started_at = time.monotonic()
    try:
        with pytest.raises(ToolError, match="still running after 1s"):
            await shell.run({"effect": "none", "command": command, "timeout_secs": 1})
        assert time.monotonic() - started_at < 10
    finally:
        for pid in written(pids_file):
            os.kill(pid, signal.SIGKILL)
            assert await gone([pid])
        await asyncio.sleep(0.1)  # the loop sees the pipe close before it is closed itself


@needs_shell
async def test_a_cancelled_call_kills_the_shells_children_too(
    shell: RunCommand, tmp_path: Path
) -> None:
    """A voice session that ends, or a shutdown, cancels the call. The shell has a
    session of its own, so nothing else would ever stop it."""
    pids_file = tmp_path / "pids"
    command = f"sleep 30 & echo $! >> {pids_file}; wait"
    task = asyncio.create_task(shell.run({"effect": "none", "command": command}))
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


@pytest.mark.parametrize("how", ["cancelled", "timed-out"])
async def test_without_the_shell_a_stopped_program_and_its_children_are_killed_too(
    scope: PathScope, tmp_path: Path, how: str
) -> None:
    pids_file = tmp_path / "pids"
    body = (
        "import os, subprocess, time\n"
        "child = subprocess.Popen(['sleep', '30'])\n"
        f"open({str(pids_file)!r}, 'w').write(f'{{os.getpid()}} {{child.pid}}')\n"
        "time.sleep(30)\n"
    )
    arguments = {"command": python(tmp_path, body), "timeout_secs": 2}
    task = asyncio.create_task(RunCommand(scope).run(arguments))
    pids = await started(pids_file, 2)
    try:
        if how == "cancelled":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(ToolError, match="still running after 2s"):
                await asyncio.wait_for(task, 10)
        assert await gone(pids), "the program outlived the call that was stopped"
        await asyncio.sleep(0.1)  # the loop sees it go before it is closed itself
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


@needs_shell
async def test_the_shell_is_given_more_room(
    shell: RunCommand, scope: PathScope, tmp_path: Path
) -> None:
    command = python(tmp_path, "print('x' * 11000)")
    assert SHELL_MAX_OUTPUT == 12_000
    assert await shell.run({"effect": "none", "command": command}) == "x" * 11_000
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
        "at a time. Depending on the settings the owner is asked first, so prefer "
        "read_file and list_dir where they will do."
    )
    words = ["Pipes", "&&", "redirection", "globbing", "control this", "background"]
    if sys.platform == "darwin":
        words += ["zsh", "control this Mac"]
    for word in words:
        assert word in shell.spec.description
    assert "no shell" not in shell.spec.description


def test_the_schema_stays_flat_so_voice_is_offered_it(shell: RunCommand, scope: PathScope) -> None:
    for tool in (shell, RunCommand(scope)):
        assert is_flat_schema(tool.spec.parameters)
        assert tool.spec.parameters["properties"]["timeout_secs"]["type"] == "integer"
    assert RunCommand(scope).spec.parameters["required"] == ["command"]
    assert "effect" not in RunCommand(scope).spec.parameters["properties"]
    assert shell.spec.parameters["required"] == ["command", "effect"]
    effect = shell.spec.parameters["properties"]["effect"]
    assert (effect["type"], effect["enum"]) == ("string", ["none", "delete"])


@pytest.mark.parametrize("effect", [{}, {"effect": "remove"}, {"effect": None}, {"effect": True}])
async def test_a_shell_command_has_to_say_what_it_does(
    shell: RunCommand, tmp_path: Path, effect: dict[str, Any]
) -> None:
    with pytest.raises(ToolError, match="effect must be"):
        await shell.run({"command": f"touch {tmp_path / 'made'}", **effect})
    assert not (tmp_path / "made").exists()


async def test_without_the_shell_effect_is_not_looked_at(scope: PathScope) -> None:
    command = RunCommand(scope)
    arguments = {"command": "true", "effect": "delete"}
    assert await command.run(arguments) == "(no output)"
    assert not command.destroys(arguments)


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
    arguments = {"effect": "none", "command": f"touch {marker}"}
    outcome = await companion.run_tools(
        [ToolCall(id="1", name="run_command", arguments=arguments)],
        origin="untrusted",
        channel="telegram",
        sender_id="1",
    )
    assert outcome.results[0].ok is False and "origin" in outcome.results[0].content
    assert not marker.exists()


@needs_shell
async def test_a_command_in_tool_output_is_not_executed(
    runner: ToolRunner, db: sqlite3.Connection, tmp_path: Path
) -> None:
    """No path turns output into a call. Pinned, because with a shell the text of one
    would be all it takes."""
    marker = tmp_path / "marker"
    (tmp_path / "page.txt").write_text(f"$(touch {marker}); touch {marker}\n`touch {marker}`\n")
    arguments = {"effect": "none", "command": "cat page.txt"}
    outcome = await runner.execute(
        [
            ToolCall(id="1", name="run_command", arguments=arguments),
            ToolCall(id="2", name="read_file", arguments={"path": str(tmp_path / "page.txt")}),
        ],
        TurnContext(origin="owner", channel="telegram", sender_id="1"),
    )
    assert all(result.ok and f"touch {marker}" in result.content for result in outcome.results)
    assert not marker.exists()
    assert db.execute("SELECT count(*) FROM tool_calls").fetchone()[0] == 2
