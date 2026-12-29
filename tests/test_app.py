"""`create_app`: the assembly itself, not any one piece of it.

Six tasks built a face bus, its routes, and the page that plays them - each with
its own passing tests and none of them reachable, because nothing constructed the
bus or mounted the routes on the app the product actually serves. This is the one
test that watches for exactly that gap: a `FaceBus` on `app.state` and `/face/stream`
in the assembled route table, the same failure shape `tests/test_reachable.py`
exists for, caught here at the one seam it cannot see (an argument, not a class).
"""

from __future__ import annotations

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
    build_wake,
    create_app,
)
from daemon.config import Settings
from daemon.face import FaceBus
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
    )

    wake, close = await build_wake(settings, bridge=object())
    try:
        names = {spec.name for spec in wake._runner(_session(tmp_path)).specs()}
    finally:
        await close()

    assert ("calendar_read" in names) is tools_enabled
    assert ("search_news" in names) is tools_enabled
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
