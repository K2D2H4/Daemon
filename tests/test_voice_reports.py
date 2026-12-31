"""The mailbox between `delegate_task`, the delegation worker and the live voice session
(daemon/voice_reports.py), and the delivery that asks it. What the session does with a
result is in tests/test_voice_conversation.py."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from test_delegation import _FakeChannel, _FakePresence, _FakeSpeaker
from test_loop import FakeChannel

from daemon import voice_reports
from daemon.delegation import DelegationWorker, deliver_result
from daemon.memory.store import Store


@pytest.fixture(autouse=True)
def no_session_left() -> Iterator[None]:
    yield
    voice_reports._live = None


def test_a_task_belongs_to_the_session_that_was_live_when_it_was_queued() -> None:
    voice_reports.queued(1)  # no session: nobody waits for it
    assert not voice_reports.waits_for(1)
    session = voice_reports.begin()
    assert not session.waiting
    voice_reports.queued(2)
    assert voice_reports.waits_for(2) and session.waiting
    assert not voice_reports.waits_for(1)


def test_a_finished_task_is_kept_for_its_session_until_it_is_said() -> None:
    session = voice_reports.begin()
    voice_reports.queued(2)
    assert voice_reports.finished(2, "made the page", written=True)
    assert not voice_reports.waits_for(2), "it has come"
    assert session.waiting, "and has not been said"
    assert session.results.popleft() == ("made the page", True)
    assert not session.waiting
    assert not voice_reports.finished(2, "again", written=True)


def test_a_session_that_is_over_gets_nothing_and_a_later_one_does_not_inherit() -> None:
    first = voice_reports.begin()
    voice_reports.queued(2)
    voice_reports.end(first)
    assert not voice_reports.waits_for(2)
    assert not voice_reports.finished(2, "made the page", written=True)
    assert not first.results
    second = voice_reports.begin()
    assert not voice_reports.waits_for(2) and not second.waiting
    # The first one's end, arriving late, does not end the second.
    voice_reports.queued(3)
    voice_reports.end(first)
    assert voice_reports.waits_for(3)


# --- the delivery -------------------------------------------------------------


async def test_a_result_for_a_live_session_is_not_tried_on_the_speaker_and_is_still_sent() -> None:
    session = voice_reports.begin()
    voice_reports.queued(7)
    speaker, channel = _FakeSpeaker(), _FakeChannel()
    route = await deliver_result(
        "만들었어요 https://example.com/p", presence=_FakePresence(True), speaker=speaker,
        channel=channel, recipient_id=None, task_id=7, session=voice_reports,
    )
    assert route == "voice_session+telegram"
    assert speaker.said == [], "it refuses while the session holds the microphone"
    assert [message.text for message in channel.sent] == ["만들었어요 https://example.com/p"]
    assert list(session.results) == [("만들었어요 https://example.com/p", True)]


async def test_a_result_that_could_not_be_sent_is_still_said_and_says_so() -> None:
    session = voice_reports.begin()
    voice_reports.queued(7)
    route = await deliver_result(
        "만들었어요", presence=_FakePresence(True), speaker=_FakeSpeaker(),
        channel=_FakeChannel(ok=False), recipient_id=None, task_id=7, session=voice_reports,
    )
    assert route == "voice_session"
    assert list(session.results) == [("만들었어요", False)]


@pytest.mark.parametrize("ended", [True, False])
async def test_with_no_live_session_for_the_task_delivery_is_as_it_was(ended: bool) -> None:
    session = voice_reports.begin()
    if ended:
        voice_reports.queued(7)
        voice_reports.end(session)
    speaker, channel = _FakeSpeaker(), _FakeChannel()
    route = await deliver_result(
        "만들었어요", presence=_FakePresence(True), speaker=speaker, channel=channel,
        recipient_id=None, task_id=7, session=voice_reports,
    )
    assert route == "both"
    assert speaker.said == ["만들었어요"] and len(channel.sent) == 1
    assert not session.results


async def test_a_session_that_ends_during_the_send_changes_nothing() -> None:
    session = voice_reports.begin()
    voice_reports.queued(7)

    class Slow(_FakeChannel):
        async def send(self, message: Any) -> None:
            voice_reports.end(session)
            await super().send(message)

    route = await deliver_result(
        "만들었어요", presence=_FakePresence(True), speaker=_FakeSpeaker(), channel=Slow(),
        recipient_id=None, task_id=7, session=voice_reports,
    )
    assert route == "telegram" and not session.results


# --- the wiring ---------------------------------------------------------------


async def test_the_apps_delegate_task_tells_the_live_session_which_task_it_queued(
    tmp_path: Path, db: Any
) -> None:
    """And the worker's delivery, given that row, finds the session waiting for it."""
    from daemon.app import _build_tools
    from daemon.config import Settings

    store = Store(db)
    settings = Settings(
        _env_file=None, DAEMON_PROVIDER="ollama", DAEMON_OLLAMA_MODEL="m",
        DAEMON_DATA_DIR=str(tmp_path), DAEMON_TOOLS_ROOTS=str(tmp_path),
        DAEMON_MCP_ENABLED=False, GEMINI_API_KEY="k",
    )
    wake = asyncio.Event()
    runner, _, _ = await _build_tools(
        settings, store, delegate_wake=wake, channel=FakeChannel([])
    )
    session = voice_reports.begin()
    tool = runner._registry.get("delegate_task")
    await tool.run({"request": "노션에 페이지 만들어줘"})
    (row,) = store.pending_tasks()
    assert wake.is_set() and voice_reports.waits_for(row["id"])

    delivered: list[str] = []

    async def run_request(request: str) -> str:
        return "만들었어요"

    async def deliver(text: str, task_row: Any) -> None:
        delivered.append(
            await deliver_result(
                text, presence=None, speaker=None, channel=_FakeChannel(),
                recipient_id=None, task_id=task_row["id"], session=voice_reports,
            )
        )

    assert await DelegationWorker(store, run_request, deliver, wake=wake).drain_once()
    assert delivered == ["voice_session+telegram"]
    assert list(session.results) == [("만들었어요", True)]
    await runner.aclose()
