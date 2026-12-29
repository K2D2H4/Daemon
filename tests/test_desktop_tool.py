"""The `desktop` tool: what a batch gives back, what waits for the owner's yes, and what
is refused. The driver and the looker are fakes; the runner and the audit are real."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from daemon.companion import Companion
from daemon.desktop.confirm import Confirmations
from daemon.desktop.driver import Control, Display
from daemon.desktop.look import Look
from daemon.desktop.marks import Marks
from daemon.desktop.runner import BatchRunner
from daemon.llm.base import ToolCall
from daemon.memory.store import Store
from daemon.tools.base import Registry, Tool, ToolError
from daemon.tools.desktop import DesktopTool
from daemon.tools.policy import ToolPolicy
from daemon.tools.runner import ToolRunner
from daemon.tools.schema import DESKTOP_TOOL_NAME
from tests.test_desktop_runner import FakeDriver

NOTE = "Display 1 of 2 (main), display 2 of 2, in that order."


class FakeLooker:
    """Draws new numbers on every look, as the real one does."""

    def __init__(self, driver: FakeDriver, marks: Marks) -> None:
        self._driver, self._marks = driver, marks
        self.looks: list[bool] = []
        self.answers = True
        self.resets = self.closes = 0

    async def look(self, *, force: bool = False) -> Look | None:
        self.looks.append(force)
        if not self.answers:
            return None
        self._marks.issue(self._driver.found, (Display(1, 0, 0, 1512, 982),))
        return Look((b"one", b"two"), NOTE)

    def reset(self) -> None:
        self.resets += 1
        self._marks.reset()

    def close(self) -> None:
        self.closes += 1


@dataclass
class Rig:
    driver: FakeDriver
    looker: FakeLooker
    runner: BatchRunner
    tool: DesktopTool


def rig(*names: str, now: Callable[[], float] | None = None, **settings: Any) -> Rig:
    driver, marks = FakeDriver(), Marks()
    driver.found = [
        Control(i, "button", name, 0, 0, 10, 10, pid=1, window=7) for i, name in enumerate(names)
    ]
    looker = FakeLooker(driver, marks)
    runner = BatchRunner(driver, settle=0, wait_seconds=0, marks=marks)
    held = Confirmations(now=now) if now else Confirmations()
    tool = DesktopTool(
        runner, looker=looker, confirmations=held, **{"settle_seconds": 0, **settings}
    )
    return Rig(driver, looker, runner, tool)


def click(name: str, effect: str = "none") -> dict[str, Any]:
    return {"steps": [{"action": "click", "effect": effect, "name": name}]}


def mark(number: int, effect: str = "none") -> dict[str, Any]:
    return {"steps": [{"action": "click", "effect": effect, "mark": number}]}


def keys(text: str) -> dict[str, Any]:
    return {"steps": [{"action": "press", "effect": "none", "text": text}]}


async def yes(it: Rig, said: str = "응, 지워") -> Any:
    """What the audited path does with an answer, without the audit."""
    arguments = it.tool.owner_answered(said)
    return None if arguments is None else await it.tool.run(arguments)


# --- a batch ------------------------------------------------------------------


async def test_a_batch_runs_and_returns_the_new_pictures():
    it = rig("내보내기")
    out = await it.tool.run(click("내보내기"))
    assert "Sent: pressed '내보내기'" in out.content and NOTE in out.content
    assert [image.data for image in out.images] == [b"one", b"two"]
    assert {image.media_type for image in out.images} == {"image/jpeg"}
    assert it.looker.looks == [True]


async def test_the_look_waits_for_the_screen_to_settle():
    it = rig("내보내기", settle_seconds=0.05)
    started = asyncio.get_running_loop().time()
    await it.tool.run(click("내보내기"))
    assert asyncio.get_running_loop().time() - started >= 0.045


async def test_a_batch_without_a_look_still_says_what_was_sent():
    it = rig("내보내기")
    it.looker.answers = False
    out = await it.tool.run(click("내보내기"))
    assert out.content.startswith("Sent: pressed '내보내기'.") and out.images == ()
    assert "No picture of the screens could be taken" in out.content


async def test_a_malformed_batch_raises_toolerror_and_sends_nothing():
    it = rig("내보내기")
    with pytest.raises(ToolError, match="unknown action"):
        await it.tool.run({"steps": [{"action": "drag", "effect": "none"}]})
    assert it.driver.calls == [] and it.looker.looks == []


async def test_a_cut_batch_says_how_many_steps_wait_for_a_fresh_look():
    it = rig("내보내기", "저장")
    steps = [*click("내보내기")["steps"], *click("저장")["steps"], *keys("enter")["steps"]]
    out = await it.tool.run({"steps": steps})
    assert it.driver.pressed == ["내보내기"]
    assert "2 more steps wait for a fresh look" in out.content


async def test_nothing_is_looked_at_when_nothing_was_sent():
    it = rig("취소")
    out = await it.tool.run(click("저장"))
    assert out.content.startswith("Not sent:") and out.images == ()
    assert it.looker.looks == []


async def test_a_step_that_may_have_arrived_is_looked_at():
    it = rig("저장")

    def fail() -> None:
        raise RuntimeError("no answer")

    it.driver.on["press"] = fail
    out = await it.tool.run(click("저장"))
    assert "may or may not have happened" in out.content and out.images


async def test_owner_spoke_stops_the_running_batch():
    it = rig("저장")
    it.driver.on["chord"] = it.tool.owner_spoke
    out = await it.tool.run({"steps": keys("a")["steps"] * 3})
    assert it.driver.count("chord") == 1
    assert "Stopped: the owner spoke. 1 of 3 steps were sent" in out.content
    del it.driver.on["chord"]
    assert "Stopped" not in (await it.tool.run(keys("b"))).content


async def test_a_second_batch_while_one_runs_is_refused_and_not_queued():
    it = rig("저장")
    release, started = threading.Event(), asyncio.Event()
    loop = asyncio.get_running_loop()

    def hang() -> None:
        loop.call_soon_threadsafe(started.set)
        release.wait(5)

    it.driver.on["chord"] = hang
    first = asyncio.create_task(it.tool.run(keys("a")))
    try:
        await asyncio.wait_for(started.wait(), 5)
        refused = await it.tool.run(click("저장"))
        assert await it.tool.look_for_speech() is None  # its own look is coming
    finally:
        release.set()
    assert refused.content.startswith("Not sent: another batch is still running")
    assert "Sent: pressed the keys a" in (await first).content
    assert it.driver.pressed == []


# --- asking first -------------------------------------------------------------


async def test_a_delete_step_holds_the_whole_batch_and_sends_nothing():
    it = rig("삭제")
    out = await it.tool.run({"steps": [*keys("a")["steps"], *keys("cmd+backspace")["steps"]]})
    assert it.driver.acts() == [] and it.tool.confirmation_pending()
    assert out.images == () and it.looker.looks == []
    assert out.content == (
        'Not sent. This would press "a"; press "cmd+backspace". Ask the owner, in one short '
        "sentence, whether to go ahead, and then wait. Do not call desktop again for this: "
        "it will be done when they say yes."
    )


async def test_a_control_named_delete_holds_even_with_effect_none():
    it = rig("삭제")
    await it.tool.run(click("삭제"))
    assert it.driver.pressed == [] and it.tool.confirmation_pending()


async def test_a_number_on_a_delete_control_holds_and_the_question_names_it():
    it = rig("저장", "휴지통 비우기")
    await it.tool.look_for_speech()
    out = await it.tool.run(mark(2))
    assert it.driver.acts() == [] and it.tool.confirmation_pending()
    assert 'This would click #2 "휴지통 비우기". Ask' in out.content


async def test_owner_answered_yes_runs_the_held_batch():
    it = rig("삭제")
    await it.tool.run(click("삭제", "delete"))
    held = await yes(it)
    assert it.driver.pressed == ["삭제"] and held.images
    assert not it.tool.confirmation_pending()
    assert await yes(it) is None


async def test_owner_answered_no_runs_nothing():
    it = rig("삭제")
    await it.tool.run(click("삭제", "delete"))
    assert await yes(it, "아니") is None
    assert await yes(it) is None
    assert it.driver.pressed == []


async def test_a_yes_covers_one_run_and_not_the_model_asking_again():
    it = rig("삭제")
    call = click("삭제", "delete")
    await it.tool.run(call)
    it.tool.owner_answered("응")
    assert (await it.tool.run(call)).content.startswith("Not sent. This would")
    assert it.driver.pressed == []
    arguments = it.tool.owner_answered("응")
    await it.tool.run(arguments)
    it.tool.new_request()
    assert (await it.tool.run(arguments)).content.startswith("Not sent. This would")
    assert it.driver.pressed == ["삭제"]


async def test_a_new_batch_while_one_is_held_drops_the_hold():
    it = rig("삭제", "저장")
    await it.tool.run(click("삭제", "delete"))
    await it.tool.run(click("저장"))
    assert not it.tool.confirmation_pending()
    assert await yes(it) is None
    assert it.driver.pressed == ["저장"]


async def test_the_owner_answering_is_a_new_request_and_keeps_the_hold():
    it = rig("삭제")
    await it.tool.run(click("삭제", "delete"))
    it.tool.new_request()
    assert await yes(it) is not None and it.driver.pressed == ["삭제"]


async def test_the_owner_starting_to_answer_does_not_make_the_held_number_old():
    it = rig("삭제")
    await it.tool.look_for_speech()
    await it.tool.run(mark(1, "delete"))
    assert await it.tool.look_for_speech() is None
    await yes(it)
    assert it.driver.pressed == ["삭제"]


# --- numbers from an older picture --------------------------------------------


async def test_an_old_number_gets_one_fresh_look_and_then_the_owner_is_asked():
    it = rig("저장")
    await it.tool.look_for_speech()
    await it.tool.look_for_speech()  # 1 is old now
    it.looker.looks.clear()

    out = await it.tool.run(mark(1))
    assert out.content == (
        "Not sent: that number is from an older picture. These are the screens now. Use a "
        f"number drawn on them.\n{NOTE}"
    )
    assert len(out.images) == 2 and it.looker.looks == [True]

    again = await it.tool.run(mark(1))
    assert again.content == (
        "Not sent. Tell the owner you could not find it, and ask what to press."
    )
    assert again.images == () and it.looker.looks == [True]
    assert it.driver.acts() == []

    it.tool.new_request()
    assert (await it.tool.run(mark(1))).images


async def test_an_old_number_without_a_look_does_not_claim_pictures():
    it = rig("저장")
    it.looker.answers = False
    out = await it.tool.run(mark(1))
    assert out.images == () and "These are the screens now" not in out.content
    assert "No picture of the screens could be taken" in out.content


async def test_what_was_sent_before_an_old_number_is_still_reported():
    it = rig("저장")
    move = {"action": "move", "effect": "none", "x": 1, "y": 1}
    out = await it.tool.run({"steps": [move, *mark(1)["steps"]]})
    assert out.content.startswith("Sent: moved the pointer to (1, 1).\nNot sent: that number")


# --- limits -------------------------------------------------------------------


async def test_the_same_batch_twice_in_a_row_is_skipped_once():
    it = rig("저장")
    await it.tool.run(click("저장"))
    skipped = await it.tool.run(click("저장"))
    assert it.driver.pressed == ["저장"] and skipped.images == ()
    assert skipped.content.startswith("Not sent: this is the batch that was just sent")
    await it.tool.run(click("저장"))
    assert it.driver.pressed == ["저장"] * 2
    it.tool.new_request()
    await it.tool.run(click("저장"))
    assert it.driver.pressed == ["저장"] * 3


async def test_more_than_20_batches_in_one_request_is_refused():
    it = rig()
    for index in range(20):
        assert "Sent" in (await it.tool.run(keys("ab"[index % 2]))).content
    refused = await it.tool.run(keys("c"))
    assert refused.content.startswith("Not sent: that is 20 batches")
    assert it.driver.count("chord") == 20
    it.tool.new_request()
    await it.tool.run(keys("c"))
    assert it.driver.count("chord") == 21


# --- the session, the end and the audit ----------------------------------------


async def test_a_new_voice_session_starts_from_1_with_nothing_held():
    it = rig("삭제")
    await it.tool.look_for_speech()
    await it.tool.run(mark(1))
    it.tool.new_session()
    assert it.looker.resets == 1 and not it.tool.confirmation_pending()
    await it.tool.look_for_speech()
    await it.tool.run(mark(1))
    assert it.tool.confirmation_pending()


async def test_speech_gets_a_look_only_when_something_changed():
    it = rig("저장")
    assert (await it.tool.look_for_speech()).note == NOTE
    assert it.looker.looks == [False]


async def test_closing_ends_the_runner_and_the_looker():
    it = rig("저장")
    await it.tool.run(click("저장"))
    await it.tool.aclose()
    assert it.looker.closes == 1
    with pytest.raises(RuntimeError):
        it.runner._worker.submit(int)


def test_it_is_a_guarded_tool_whose_preview_is_its_steps():
    tool = rig().tool
    assert isinstance(tool, Tool)
    assert tool.spec.name == DESKTOP_TOOL_NAME and tool.risk == "guarded"
    assert tool.preview({"steps": [*keys("cmd+s")["steps"], *click("저장", "send")["steps"]]}) == (
        'press "cmd+s"; click "저장" [send]'
    )
    assert "unknown action" in tool.preview({"steps": [{"action": "drag"}]})


async def test_the_held_batch_leaves_its_own_audit_row(tmp_path: Path):
    it = rig("삭제")
    store = Store.open(tmp_path / "daemon.sqlite3")
    registry = Registry()
    registry.register(it.tool)
    policy = ToolPolicy(store, mode="full")
    companion = Companion(
        None, data_dir=tmp_path, tools=ToolRunner(registry, policy, store)  # type: ignore[arg-type]
    )
    who = {"origin": "owner", "channel": "voice", "sender_id": None}
    try:
        call = ToolCall(id="1", name=DESKTOP_TOOL_NAME, arguments=click("삭제", "delete"))
        await companion.run_tools([call], **who)
        assert await companion.run_held_desktop(it.tool, "아니", **who) is None
        assert len(store.recent_tool_calls()) == 1

        await companion.run_tools([call], **who)
        result = await companion.run_held_desktop(it.tool, "응", **who)
        rows = store.recent_tool_calls()
    finally:
        store.close()
    assert it.driver.pressed == ["삭제"]
    assert result.ok and result.images and result.name == DESKTOP_TOOL_NAME
    assert len(rows) == 3
    ran = [row for row in rows if "Sent: pressed '삭제'" in (row["output_excerpt"] or "")]
    assert len(ran) == 1 and ran[0]["ran"] and ran[0]["preview"] == 'click "삭제" [delete]'


async def test_a_yes_that_is_not_the_owners_runs_nothing(tmp_path: Path):
    it = rig("삭제")
    store = Store.open(tmp_path / "daemon.sqlite3")
    registry = Registry()
    registry.register(it.tool)
    companion = Companion(
        None,  # type: ignore[arg-type]
        data_dir=tmp_path,
        tools=ToolRunner(registry, ToolPolicy(store, mode="full"), store),
    )
    try:
        await it.tool.run(click("삭제", "delete"))
        result = await companion.run_held_desktop(
            it.tool, "응", origin="untrusted", channel="voice", sender_id=None
        )
    finally:
        store.close()
    assert not result.ok and it.driver.pressed == []
