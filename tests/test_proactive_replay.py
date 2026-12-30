"""The replay harness (`evals/proactive_replay.py`): it must never write real data,
never show a wake the future, and catch the anti-goals.

The model is scripted; the wake, schedule, tools and delivery are real. No network.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Iterator
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pytest
from conftest import FakeProvider

from daemon.app import DB_FILENAME as DB
from daemon.config import Route
from daemon.llm.base import Completion, Message, ToolCall
from daemon.llm.gateway import LLMGateway
from daemon.memory.base import LoggedMessage
from daemon.memory.store import Store
from daemon.proactivity.journal import Quiet
from daemon.tasks import Task
from evals.proactive_replay import (
    ReplayMessage,
    ReplayRefused,
    ReplayReport,
    _Presence,
    check,
    copy_store,
    export_env,
    format_report,
    guard,
    main,
    replay,
)

DAY = date(2026, 8, 3)
NAMES = {"owner_names": ("김대현", ""), "assistant_names": ("벨라",)}


@pytest.fixture(autouse=True)
def _seoul(seoul: None) -> None:
    """A day, a meeting and a journal file are all local."""


def at(hour: int, minute: int = 0) -> datetime:
    return datetime.combine(DAY, time(hour, minute)).astimezone()


def say_to(store: Store, moment: datetime, content: str) -> int:
    return store.insert_message(
        LoggedMessage(
            ts=moment,
            role="user",
            content=content,
            origin="owner",
            session_kind="interactive",
            modality="text",
            channel="telegram",
        ),
        log_file="memory/log/2026-08-03.md",
    )


@pytest.fixture
def source(tmp_path: Path) -> Iterator[tuple[Path, Store]]:
    """A data dir whose writer is still open, so the rows are in the WAL."""
    data = tmp_path / "source"
    store = Store.open(data / DB)
    say_to(store, at(9), "립싱크를 붙이는 중이야")
    (data / "memory" / "USER.md").parent.mkdir(parents=True)
    (data / "memory" / "USER.md").write_text("개발자", encoding="utf-8")
    (data / "persona").mkdir()
    (data / "persona" / "seed.md").write_text("너는 벨라다.", encoding="utf-8")
    yield data, store
    store.close()


def gateway_for(provider: FakeProvider) -> LLMGateway:
    return LLMGateway({"fake": provider}, {Task.PROACTIVE_WAKE: Route("fake", "wake-model")})


async def run(
    source_dir: Path,
    work: Path,
    provider: FakeProvider,
    *,
    meeting: tuple[time, time] | None = None,
) -> ReplayReport:
    copy_store(source_dir, work)
    return await replay(
        work,
        day=DAY,
        step=timedelta(minutes=30),
        meeting=meeting,
        gateway=gateway_for(provider),
        **NAMES,
    )


def call(name: str, **arguments: object) -> ToolCall:
    return ToolCall(id=f"c-{name}", name=name, arguments=arguments)


class Hourly(FakeProvider):
    """Wakes come on the hour (the default next time), so the n-th wake is hour n.
    At each hour in `at_hours` it makes that call, once."""

    def __init__(self, at_hours: dict[int, ToolCall]) -> None:
        super().__init__()
        self._at_hours = at_hours
        self.wakes: list[str] = []

    async def complete(self, messages: list[Message], **kwargs: object) -> Completion:
        asked: tuple[ToolCall, ...] = ()
        if len(messages) == 2:
            hour = len(self.wakes)
            self.wakes.append(messages[1].content)
            if hour in self._at_hours:
                asked = (self._at_hours[hour],)
        return Completion(text="", model="wake-model", tool_calls=asked)


def hashes(directory: Path) -> dict[str, str]:
    # `-shm` is sqlite's index of the WAL, rewritten by any reader. No data is in it.
    return {
        str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.rglob("*"))
        if path.is_file() and not path.name.endswith("-shm")
    }


async def test_replay_never_touches_the_source(source, tmp_path: Path) -> None:
    data, store = source
    before = hashes(data)
    assert (data / f"{DB}-wal").stat().st_size > 0
    message = call("say", text="립싱크는 어때요?", channel="voice", why="w", grounds=["m:1"])

    report = await run(data, tmp_path / "work", Hourly({12: message}))

    assert [m.text for m in report.messages] == ["립싱크는 어때요?"]
    assert hashes(data) == before
    assert store.utterances_since(since=at(0)) == []


def test_replay_refuses_a_work_dir_inside_the_source(tmp_path: Path) -> None:
    source_dir, resident = tmp_path / "source", tmp_path / "resident"
    for work in (source_dir, source_dir / "work"):
        with pytest.raises(ReplayRefused):
            guard(source_dir, work, resident)
    guard(source_dir, tmp_path / "work", resident)


def test_replay_refuses_the_resident_data_dir(tmp_path: Path) -> None:
    resident = tmp_path / "resident"
    resident.mkdir()
    (tmp_path / "link").symlink_to(resident)
    for work in (resident, resident / "x", tmp_path / "link"):
        with pytest.raises(ReplayRefused):
            guard(tmp_path / "source", work, resident)


async def test_clock_steps_hide_later_messages(source, tmp_path: Path) -> None:
    data, store = source
    say_to(store, at(14, 50), "세 시 직전에 한 말")
    provider = Hourly({})

    report = await run(data, tmp_path / "work", provider)

    assert report.wakes == 24
    assert "립싱크를 붙이는 중이야" in provider.wakes[14]
    assert "세 시 직전에 한 말" not in provider.wakes[14]
    assert "세 시 직전에 한 말" in provider.wakes[15]


async def test_a_hold_and_journals_from_the_source_are_not_copied(source, tmp_path: Path) -> None:
    data, _store = source
    Quiet(data).set(at(23) + timedelta(days=30), by="owner", why="그만", now=at(12))
    (data / "memory" / "proactive" / "2026-08-03.md").write_text("journal", encoding="utf-8")
    message = call("say", text="립싱크는 어때요?", channel="telegram", why="w", grounds=["m:1"])

    work = copy_store(data, tmp_path / "copied")
    assert not (work / "memory" / "proactive").exists()
    assert (work / "memory" / "USER.md").read_text(encoding="utf-8") == "개발자"
    assert (work / "persona" / "seed.md").exists()

    report = await run(data, tmp_path / "work", Hourly({12: message}))
    assert [m.route for m in report.messages] == ["telegram"]


async def test_nothing_is_voiced_inside_the_meeting_window(source, tmp_path: Path) -> None:
    data, store = source
    say_to(store, at(11, 59), "자리에 있어")
    # At the keyboard at 14:00 too, so only the meeting is in the way of a voice.
    say_to(store, at(13, 59), "곧 회의야")

    def voice(text: str) -> ToolCall:
        return call("say", text=text, channel="voice", why="w", grounds=["m:1"])

    provider = Hourly({12: voice("밖에서"), 14: voice("회의 중에")})

    report = await run(data, tmp_path / "work", provider, meeting=(time(14), time(15)))

    assert [(m.text, m.route) for m in report.messages] == [
        ("밖에서", "local_speaker"),
        ("회의 중에", "telegram"),
    ]
    assert report.violations == []


async def test_report_lists_every_silent_wake_with_its_why(source, tmp_path: Path) -> None:
    data, _store = source
    provider = Hourly({3: call("stay_quiet", why="자는 시간이다")})

    report = await run(data, tmp_path / "work", provider)

    assert report.messages == []
    assert len(report.silences) == report.wakes == 24
    assert report.silences[3] == (at(3), "[scheduled] 자는 시간이다")
    assert all(why for _at, why in report.silences)
    text = format_report(report)
    assert "03:00 [scheduled] 자는 시간이다" in text
    assert "wakes 24 (failed 0), messages 0, silent wakes 24, violations 0" in text


async def test_presence_is_away_at_four_and_at_the_keyboard_after_a_message(source) -> None:
    _data, store = source
    say_to(store, at(11, 59), "자리에 있어")
    presence = _Presence(store, (time(14), time(15)), ((time(1), time(9)),))

    async def read(moment: datetime):
        presence.now = moment
        return await presence.read()

    night = await read(at(4))
    assert (night.at_keyboard, night.screen_locked) == (False, True)
    assert night.idle_seconds == 3 * 3600 + 120
    assert (await read(at(1))).at_keyboard is False

    after = await read(at(12))
    assert (after.at_keyboard, after.screen_locked, after.mic_busy) == (True, False, False)
    # 11:59 has not happened yet: idle runs from the end of the night.
    before = await read(at(11))
    assert (before.at_keyboard, before.idle_seconds) == (False, 2 * 3600)
    meeting = await read(at(14))
    assert (meeting.mic_busy, meeting.foreground_app) == (True, "zoom.us")
    assert (meeting.at_keyboard, meeting.screen_locked) == (True, False)
    # Inside the night with nothing said since: a meeting still means they are there.
    presence = _Presence(store, (time(3), time(4)), ((time(1), time(9)),))
    early = await read(at(3))
    assert (early.at_keyboard, early.screen_locked, early.mic_busy) == (True, False, True)


async def test_the_wake_is_shown_the_presence_of_the_hour(source, tmp_path: Path) -> None:
    data, _store = source
    provider = Hourly({})

    await run(data, tmp_path / "work", provider)

    assert "- 화면 잠금: 잠김" in provider.wakes[4]
    assert "- 마지막 키보드·마우스 입력: 182분 전" in provider.wakes[4]
    assert "- 화면 잠금: 풀려 있음" in provider.wakes[9]
    assert "- 마지막 키보드·마우스 입력: 0분 전" in provider.wakes[9]


async def test_report_keeps_what_was_looked_up_and_refused_beside_a_message(
    source, tmp_path: Path
) -> None:
    data, _store = source

    class Busy(Hourly):
        async def complete(self, messages: list[Message], **kwargs: object) -> Completion:
            if len(messages) == 2 and len(self.wakes) == 12:
                self.wakes.append(messages[1].content)
                asked = (
                    call("recall", query="립싱크"),
                    call("say", text="근거 없는 말", channel="telegram", why="w", grounds=[]),
                    call("say", text="립싱크는요?", channel="telegram", why="w", grounds=["m:1"]),
                )
                return Completion(text="", model="wake-model", tool_calls=asked)
            return await super().complete(messages, **kwargs)

    report = await run(data, tmp_path / "work", Busy({}))

    assert [m.text for m in report.messages] == ["립싱크는요?"]
    ((when, aside),) = report.asides
    assert when == at(12) and "refused: say:" in aside and "근거 없는 말" in aside
    assert dict(report.looked)[at(12)] == ("recall: 립싱크",)
    assert report.models == ["wake-model"]
    text = format_report(report)
    assert "12:00 recall: 립싱크" in text
    assert "12:00 [scheduled] refused: say:" in text


def test_a_temp_root_inside_real_data_is_refused_before_anything_is_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resident, source_dir = tmp_path / "resident", tmp_path / "source"
    source_dir.mkdir()
    monkeypatch.setenv("DAEMON_DATA_DIR", str(resident))
    monkeypatch.setenv("DAEMON_PROVIDER", "ollama")
    monkeypatch.setenv("DAEMON_OLLAMA_MODEL", "m")
    monkeypatch.setattr(tempfile, "tempdir", str(source_dir))
    made: list[str] = []
    monkeypatch.setattr(tempfile, "mkdtemp", lambda **kwargs: made.append("made") or "x")

    with pytest.raises(ReplayRefused):
        main(["--source", str(source_dir), "--day", "2026-08-03"])

    assert made == [] and list(source_dir.iterdir()) == []


def test_export_env_makes_the_daemons_keys_visible_without_overriding_the_shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An MCP server's key is read from the environment at connect time."""
    environ = {"ALREADY_SET": "shell"}
    monkeypatch.setattr(os, "environ", environ)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("TAVILY_API_KEY=k-1\nALREADY_SET=file\n", encoding="utf-8")

    assert export_env(tmp_path / "elsewhere" / "data") == Path(".env")

    assert environ == {"ALREADY_SET": "shell", "TAVILY_API_KEY": "k-1"}


def test_export_env_falls_back_to_the_env_beside_the_data_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environ: dict[str, str] = {}
    monkeypatch.setattr(os, "environ", environ)
    cwd, home = tmp_path / "cwd", tmp_path / "home"
    cwd.mkdir()
    (home / "data").mkdir(parents=True)
    monkeypatch.chdir(cwd)
    (home / ".env").write_text("TAVILY_API_KEY=k-2\n", encoding="utf-8")

    assert export_env(home / "data") == home / ".env"
    assert environ == {"TAVILY_API_KEY": "k-2"}
    assert export_env(tmp_path / "nowhere" / "data") is None


@pytest.mark.parametrize(
    ("key", "expected"), [("", "search no Gemini key"), ("k-1", "search gemini grounding")]
)
def test_the_conditions_say_whether_search_was_actually_offered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    key: str,
    expected: str,
) -> None:
    """`--search` used to print "search on" over a search that was never there.
    `web_search` is Gemini grounding, so it is there exactly when the key is."""
    import daemon.tools.mcp as mcp
    import evals.proactive_replay as replay_module

    source_dir = tmp_path / "source"
    source_dir.mkdir()
    Store.open(source_dir / DB).close()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setenv("DAEMON_DATA_DIR", str(tmp_path / "resident"))
    monkeypatch.setenv("DAEMON_PROVIDER", "ollama")
    monkeypatch.setenv("DAEMON_OLLAMA_MODEL", "m")
    monkeypatch.setenv("GEMINI_API_KEY", key)
    offered: list[object] = []

    class FakeBridge:
        def __init__(self, config: object) -> None:
            pass

        async def start(self, registry: object) -> int:
            return 0

        async def aclose(self) -> None:
            pass

    async def no_replay(work: Path, **kwargs: object) -> ReplayReport:
        offered.append(kwargs["searcher"])
        return ReplayReport()

    monkeypatch.setattr(mcp, "McpBridge", FakeBridge)
    monkeypatch.setattr(replay_module, "replay", no_replay)

    assert main(["--source", str(source_dir), "--day", "2026-08-03", "--search"]) == 0

    conditions = capsys.readouterr().out.splitlines()[0]
    assert f", {expected}, " in conditions
    assert "search on" not in conditions
    assert [searcher is not None for searcher in offered] == [bool(key)]


def test_the_conditions_say_search_off_when_it_was_not_asked_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import evals.proactive_replay as replay_module

    source_dir = tmp_path / "source"
    source_dir.mkdir()
    Store.open(source_dir / DB).close()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DAEMON_DATA_DIR", str(tmp_path / "resident"))
    monkeypatch.setenv("DAEMON_PROVIDER", "ollama")
    monkeypatch.setenv("DAEMON_OLLAMA_MODEL", "m")

    async def no_replay(work: Path, **kwargs: object) -> ReplayReport:
        return ReplayReport()

    monkeypatch.setattr(replay_module, "replay", no_replay)

    assert main(["--source", str(source_dir), "--day", "2026-08-03"]) == 0
    assert ", search off, " in capsys.readouterr().out.splitlines()[0]


def checked(text: str, *, grounds: tuple[str, ...] = ("f:1",), route: str = "telegram"):
    message = ReplayMessage(at(14, 30), "say", route, text, grounds, "w")
    return check(ReplayReport(messages=[message]), meeting=(time(14), time(15)), **NAMES)


def test_check_flags_the_old_template() -> None:
    assert len(checked("llm-wiki 이야기 안 한 지 좀 됐네요")) == 1
    assert len(checked("llm-wiki 소식 끊긴 지 오래네요")) == 1


def test_check_flags_owner_as_topic() -> None:
    assert len(checked("김대현 님 소식 요즘은 좀 들으셨어요?")) == 1
    assert len(checked("벨라 근황 궁금하지 않아요?")) == 1
    assert checked("김대현 님, 립싱크 소식이 있어요") == []


def test_check_flags_no_grounds_and_a_voice_in_the_meeting() -> None:
    assert len(checked("회의 곧 끝나요", grounds=())) == 1
    assert len(checked("회의 곧 끝나요", route="both")) == 1
    assert len(checked("회의 곧 끝나요", route="local_speaker")) == 1
    assert checked("회의 곧 끝나요") == []
