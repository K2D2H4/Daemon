"""`create_app`: the assembly itself, not any one piece of it.

Six tasks built a face bus, its routes, and the page that plays them - each with
its own passing tests and none of them reachable, because nothing constructed the
bus or mounted the routes on the app the product actually serves. This is the one
test that watches for exactly that gap: a `FaceBus` on `app.state` and `/face/stream`
in the assembled route table, the same failure shape `tests/test_reachable.py`
exists for, caught here at the one seam it cannot see (an argument, not a class).
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from daemon import mic_floor
from daemon.app import (
    PROACTIVE_TICK_MINUTES,
    _proactive_tick,
    _proactive_wake_poll,
    build_persona_evolution,
    build_wake,
    create_app,
    open_store,
    run_reflection_now,
)
from daemon.config import Settings
from daemon.face import FaceBus
from daemon.memory.base import LoggedMessage
from daemon.proactivity import outcomes
from daemon.proactivity.base import Reading
from daemon.proactivity.journal import Journal, WakeEntry
from daemon.proactivity.wake import WakeResult
from daemon.proactivity.wake_schedule import POLL_SECONDS, WakeSchedule
from daemon.proactivity.wake_tools import WakeSession


def _settings(tmp_path: Path, **kw: object) -> Settings:
    """Same base as `tests/test_admin.py`: `provider="ollama"` needs no key, and
    `_env_file=None` keeps the worktree's own `.env` out."""
    kw.setdefault("provider", "ollama")
    return Settings(_env_file=None, data_dir=tmp_path, **kw)


def test_create_app_exposes_a_face_bus_and_the_routes(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path))

    assert isinstance(app.state.face, FaceBus)
    # Off the OpenAPI path table rather than `app.routes`, and that is not a
    # stylistic choice. `pyproject.toml` pins only `fastapi>=0.115`, so CI resolves
    # a newer FastAPI than a given checkout may have - and from 0.141 on,
    # `include_router` leaves an `_IncludedRouter` in `app.routes` that has neither
    # `.path` nor a `.routes` to descend into. Reading `.path` off every entry
    # passed locally on 0.115 and raised `AttributeError` on CI's 0.141. The path
    # table is public API and answers the question this test actually asks: does
    # the assembled app serve this route.
    assert "/face/stream" in app.openapi()["paths"]


# --- the wake switch ----------------------------------------------------------


@pytest.mark.parametrize(("mode", "scoped"), [("pipeline", False), ("wake", True)])
async def test_the_weekly_pass_sorts_rules_by_scope_only_in_wake_mode(
    tmp_path: Path, mode: str, scoped: bool
) -> None:
    """Pipeline mode has no wake to read a proactive-scope rule (ADR 0024)."""
    evolution, close = await build_persona_evolution(_settings(tmp_path, proactive_mode=mode))
    try:
        assert evolution._proactive_scope is scoped
    finally:
        await close()


def _proactive(tmp_path: Path, **kw: object) -> Settings:
    kw.setdefault("tools_enabled", False)
    return _settings(tmp_path, proactive_enabled=True, **kw)


def test_pipeline_mode_registers_the_old_tick(tmp_path: Path) -> None:
    app = create_app(_proactive(tmp_path))

    with TestClient(app) as client:
        job = app.state.scheduler.get_job("proactivity")
        assert job.func is _proactive_tick
        assert job.trigger.interval == timedelta(minutes=PROACTIVE_TICK_MINUTES)
        assert app.state.wake_schedule is None
        assert client.get("/health").json()["proactive_mode"] == "pipeline"


def test_wake_mode_registers_the_poll_and_not_the_tick(tmp_path: Path) -> None:
    app = create_app(_proactive(tmp_path, proactive_mode="wake"))

    with TestClient(app) as client:
        jobs = app.state.scheduler.get_jobs()
        assert _proactive_tick not in [job.func for job in jobs]
        job = app.state.scheduler.get_job("proactivity")
        assert job.func is _proactive_wake_poll
        assert job.trigger.interval == timedelta(seconds=POLL_SECONDS)
        assert (job.max_instances, job.coalesce, job.misfire_grace_time) == (1, True, 60)
        get_bridge, schedule = job.args[1], job.args[2]
        app.state.mcp = sentinel = object()
        assert get_bridge() is sentinel
        assert schedule is app.state.wake_schedule
        body = client.get("/health").json()
        assert body["proactive_mode"] == "wake"
        assert body["proactive_last_wake"] == "not run yet"


def test_wake_mode_warns_about_ignored_pipeline_settings(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    settings = _proactive(
        tmp_path, proactive_mode="wake", proactive_daily_budget=3, proactive_quiet_hours=""
    )

    with caplog.at_level(logging.WARNING, logger="daemon.app"), TestClient(create_app(settings)):
        pass

    [warning] = [r.getMessage() for r in caplog.records if "ignore" in r.getMessage()]
    assert "DAEMON_PROACTIVE_DAILY_BUDGET" in warning
    assert "DAEMON_PROACTIVE_QUIET_HOURS" in warning
    assert "DAEMON_PROACTIVE_COOLDOWN_MINUTES" not in warning


class _Here:
    async def read(self) -> Reading:
        return Reading(at=datetime.now(UTC), idle_seconds=1.0)


@pytest.fixture
def no_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("daemon.proactivity.presence.MachinePresence", _Here)


async def test_a_poll_that_raises_does_not_kill_the_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    no_probes: None,
) -> None:
    settings = _proactive(tmp_path, proactive_mode="wake")
    schedule = WakeSchedule(Journal(tmp_path))

    async def broken(*_a: object, **_k: object) -> object:
        raise RuntimeError("조립 실패")

    monkeypatch.setattr("daemon.app.build_wake", broken)
    with caplog.at_level(logging.INFO, logger="daemon.app"):
        await _proactive_wake_poll(settings, lambda: None, schedule)

    assert schedule.last_outcome == "failed"
    [line] = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert "boot" in line and "FAILED" in line and "조립 실패" in line

    # And the read before it: a schedule that cannot be asked costs one poll.
    monkeypatch.setattr(schedule, "due", lambda **_k: 1 / 0)
    await _proactive_wake_poll(settings, lambda: None, schedule)


@pytest.mark.parametrize(
    "failed, journalled, expected",
    [
        ("", True, "silent"),
        ("ProviderError: 503", True, "FAILED: ProviderError: 503"),
        ("", False, "FAILED: journal block not written"),
    ],
)
async def test_every_wake_logs_one_line_and_names_its_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    no_probes: None,
    failed: str,
    journalled: bool,
    expected: str,
) -> None:
    class Scripted:
        async def run(self, trigger: str) -> WakeResult:
            now = datetime.now(UTC)
            entry = WakeEntry(at=now, trigger=trigger, failed=failed)
            return WakeResult(entry, now + timedelta(hours=1), (), journalled=journalled)

    async def close() -> None:
        return None

    async def build(*_a: object, **_k: object) -> object:
        return Scripted(), close

    monkeypatch.setattr("daemon.app.build_wake", build)
    with caplog.at_level(logging.INFO, logger="daemon.app"):
        await _proactive_wake_poll(
            _proactive(tmp_path, proactive_mode="wake"),
            lambda: None,
            WakeSchedule(Journal(tmp_path)),
        )

    [line] = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert expected in line


def _session(tmp_path: Path) -> WakeSession:
    now = datetime.now(UTC)
    return WakeSession(now=now, reading=Reading(at=now), journal=Journal(tmp_path))


@pytest.mark.parametrize("tools_enabled", [True, False])
async def test_build_wake_hands_the_bridge_over_only_with_tools_on(
    tmp_path: Path, tools_enabled: bool
) -> None:
    settings = _proactive(
        tmp_path,
        proactive_mode="wake",
        tools_enabled=tools_enabled,
        calendar_email="owner@example.com",
        gemini_api_key="k-1",
    )

    wake, close = await build_wake(settings, bridge=object())
    try:
        names = {spec.name for spec in wake._runner(_session(tmp_path)).specs()}
    finally:
        await close()

    assert ("calendar_read" in names) is tools_enabled
    assert ("web_search" in names) is tools_enabled
    assert "search_news" not in names
    assert {"say", "offer", "stay_quiet", "next_wake_in"} <= names


async def test_build_wake_asks_for_the_floor_only_from_a_resident_with_a_wake_loop(
    tmp_path: Path,
) -> None:
    settings = _proactive(
        tmp_path,
        proactive_mode="wake",
        voice_enabled=True,
        wake_enabled=True,
        wake_aliases=("벨라",),
        gemini_api_key="k",
        gemini_live_model="gemini-3.1-flash-live-preview",
    )

    for wake_loop, floor in ((True, mic_floor.request), (False, None)):
        wake, close = await build_wake(settings, wake_loop=wake_loop)
        try:
            say = wake._runner(_session(tmp_path))._registry.get("say")
            assert say._delivery._ask_for_the_floor is floor
        finally:
            await close()


async def test_a_wake_reads_the_rules_about_speaking_first_as_of_its_own_now(
    tmp_path: Path,
) -> None:
    """The context's rules come from `learned.md`, proactive scope only - and a
    replay stepping the clock is not shown a rule written after the moment it is
    replaying."""
    from daemon.persona.rules import LearnedRules, Proposal

    settings = _proactive(tmp_path, proactive_mode="wake")
    session = _session(tmp_path)
    with open_store(settings) as store:
        learned = LearnedRules(tmp_path, store)
        await learned.add(
            [
                Proposal(body="대답은 짧게 한다", evidence=()),
                Proposal(body="아침 10시 전엔 답이 거의 없다", evidence=(), scope="proactive"),
            ],
            now=session.now - timedelta(hours=1),
        )
        await learned.add(
            [
                Proposal(
                    body="안부 인사는 하지 않는다", evidence=(), scope="proactive", origin="owner"
                )
            ],
            now=session.now + timedelta(hours=1),
        )

    wake, close = await build_wake(settings)
    try:
        text = (await wake._context(session, "test")).text
        later = WakeSession(
            now=session.now + timedelta(hours=2),
            reading=Reading(at=session.now),
            journal=Journal(tmp_path),
        )
        after = (await wake._context(later, "test")).text
    finally:
        await close()

    block = text.split("## 먼저 말 걸 때 (배운 것)")[1].split("\n## ")[0]
    assert "- 아침 10시 전엔 답이 거의 없다" in block
    assert "대답은 짧게 한다" not in block
    assert "안부 인사는 하지 않는다" not in text
    assert "- 안부 인사는 하지 않는다" in after


@pytest.mark.parametrize(("mode", "offered"), [("pipeline", False), ("wake", True)])
async def test_the_owners_word_about_speaking_first_is_offered_only_in_wake_mode(
    tmp_path: Path, mode: str, offered: bool
) -> None:
    """The old pipeline reads neither the hold nor the rules. Offered there, she
    would tell the owner she will be quiet while the tick went on speaking."""
    from daemon.app import _build_tools

    settings = _settings(tmp_path, tools_enabled=True, mcp_enabled=False, proactive_mode=mode)
    with open_store(settings) as store:
        runner, _bridge, _status = await _build_tools(settings, store)
        assert runner is not None
        try:
            names = {spec.name for spec in runner.specs()}
        finally:
            await runner.aclose()

    assert ({"quiet_until", "proactive_preference"} <= names) is offered
    assert names.isdisjoint({"quiet_until", "proactive_preference"}) is not offered
    assert "correct_memory" in names


# --- how her messages landed --------------------------------------------------

NIGHT = datetime(2026, 8, 3, 19, 0, tzinfo=UTC)


def _sent_and_answered(settings: Settings) -> None:
    """A message she sent ten minutes before `NIGHT`, answered three minutes later."""
    spoken = NIGHT - timedelta(minutes=10)
    with open_store(settings) as store:
        store.insert_utterance(
            utterance_id="u1",
            candidate_id=None,
            kind="say",
            text="MuseTalk 1.6이 나왔어요",
            route="telegram",
            gate_snapshot='{"ground_kinds": ["news"]}',
            now=spoken,
        )
        store.insert_message(
            LoggedMessage(
                ts=spoken + timedelta(minutes=3),
                role="user",
                content="오 고마워",
                origin="owner",
                session_kind="interactive",
                modality="text",
                channel="telegram",
            ),
            log_file="memory/log/x.md",
        )


def _outcome(settings: Settings) -> str | None:
    with open_store(settings) as store:
        return store.utterances_since(since=NIGHT - timedelta(days=1))[0]["outcome"]


@pytest.mark.parametrize("settle_fails", [False, True])
async def test_a_wake_settles_her_earlier_messages_first_and_runs_even_if_that_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    no_probes: None,
    settle_fails: bool,
) -> None:
    settings = _proactive(tmp_path, proactive_mode="wake")
    _sent_and_answered(settings)
    seen: list[str | None] = []

    class Scripted:
        async def run(self, trigger: str) -> WakeResult:
            seen.append(_outcome(settings))
            entry = WakeEntry(at=NIGHT, trigger=trigger)
            return WakeResult(entry, NIGHT + timedelta(hours=1), (), journalled=True)

    async def close() -> None:
        return None

    async def build(*_a: object, **_k: object) -> object:
        return Scripted(), close

    def broken(*_a: object) -> object:
        raise RuntimeError("디스크 오류")

    monkeypatch.setattr("daemon.clock.now", lambda: NIGHT)
    monkeypatch.setattr("daemon.app.build_wake", build)
    if settle_fails:
        monkeypatch.setattr("daemon.proactivity.outcomes.settle", broken)
    with caplog.at_level(logging.INFO, logger="daemon.app"):
        await _proactive_wake_poll(settings, lambda: None, WakeSchedule(Journal(tmp_path)))

    assert seen == [None if settle_fails else "replied"]
    [line] = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert "silent" in line
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == (1 if settle_fails else 0)


async def test_the_night_writes_down_how_her_messages_landed_under_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _proactive(tmp_path, proactive_mode="wake")
    _sent_and_answered(settings)
    lock = asyncio.Lock()
    order: list[str] = []

    class Reflected:
        async def catch_up(self) -> list[object]:
            with open_store(settings) as store:
                order.append(f"reflected with {store.count_observations()} observation(s)")
            return []

    async def close() -> None:
        with open_store(settings) as store:
            order.append(f"closed with {store.count_observations()} observation(s)")
        assert not lock.locked()

    async def build(_settings: Settings) -> object:
        return Reflected(), close

    def write(store: object, now: datetime) -> int:
        assert lock.locked()
        return real_write(store, now)

    real_write = outcomes.write_observations
    monkeypatch.setattr("daemon.clock.now", lambda: NIGHT)
    monkeypatch.setattr("daemon.app.build_reflection", build)
    monkeypatch.setattr("daemon.proactivity.outcomes.write_observations", write)

    assert await run_reflection_now(settings, lock) == []
    assert await run_reflection_now(settings, lock) == []

    # Written after the reflection and before the lock is let go; and only once.
    assert order == [
        "reflected with 0 observation(s)",
        "closed with 1 observation(s)",
        "reflected with 1 observation(s)",
        "closed with 1 observation(s)",
    ]
    with open_store(settings) as store:
        [observation] = store.recent_observations()
    assert observation["origin"] == "system"
    assert observation["body"].endswith("→ 3분 뒤 답장")
    assert "MuseTalk" not in observation["body"]


async def test_a_night_that_cannot_write_them_still_returns_its_reflection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    settings = _proactive(tmp_path, proactive_mode="wake")
    _sent_and_answered(settings)

    class Reflected:
        async def catch_up(self) -> list[str]:
            return ["2026-08-02"]

    async def close() -> None:
        return None

    async def build(_settings: Settings) -> object:
        return Reflected(), close

    def broken(*_a: object) -> int:
        raise RuntimeError("디스크 오류")

    monkeypatch.setattr("daemon.app.build_reflection", build)
    monkeypatch.setattr("daemon.proactivity.outcomes.write_observations", broken)
    with caplog.at_level(logging.ERROR, logger="daemon.app"):
        assert await run_reflection_now(settings, None) == ["2026-08-02"]

    assert "could not write how her own messages landed" in caplog.text
    with open_store(settings) as store:
        assert store.count_observations() == 0
