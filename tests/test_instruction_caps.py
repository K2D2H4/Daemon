"""The standing instruction list is never cut silently (docs/adr/0028, corrections of
2027-01-01, R8 and R4).

The audit's case (p8): a 525-character procedure was cut mid-step with "…", losing
its last step, "마지막으로 반드시 사용자에게 확인을 받는다". And the packing stopped at
the first line that did not fit, so that one line took every older instruction out
of the prompt with it - the guitar one included - behind a note that named nothing.
The recall tool then labelled an instruction it found as a fact.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from daemon.companion import (
    STANDING_HEADER,
    STANDING_INSTRUCTION_CHARS,
    render_standing,
    within,
)
from daemon.memory import curated
from daemon.memory.recall import MemoryRecall
from daemon.memory.standing import StandingReader
from daemon.memory.store import Store
from daemon.proactivity.wake_context import _instructions_block
from daemon.tools.recall_tool import OwnerRecall

T0 = datetime(2026, 12, 31, 7, 0, tzinfo=UTC)
LAST_STEP = "마지막으로 반드시 사용자에게 확인을 받는다."


@pytest.fixture
def store(db: Any) -> Store:
    return Store(db)


async def _said(tier: curated.CuratedMemory, body: str, minutes: int, **kw: Any) -> int:
    at = T0 + timedelta(minutes=minutes)
    return await tier.add(body, kind="instruction", origin="owner", session_kind="voice",
                          modality="voice", route="remember", session_id="v", observed_at=at,
                          now=at, **kw)


async def _p8(data_dir: Path, store: Store) -> tuple[int, int, list[int]]:
    tier = curated.CuratedMemory(data_dir, store)
    guitar = await _said(tier, "사용자가 기타 연습 사이트를 띄워달라고 하면 "
                               "/Users/x/Guitar/start.command 를 연다.", 0)
    step = "단계: 프로젝트 폴더의 설정 파일을 확인하고 결과를 짧게 보고한다."
    steps = " ".join(f"{n}{step}" for n in range(1, 13))
    procedure = f"사용자가 '배포 준비' 라고 하면 다음 순서로 한다. {steps} {LAST_STEP}"
    long = await _said(tier, procedure, 1)
    topic = "이야기를 하면 관련 메모 폴더 {n}번을 먼저 확인하고 답한다."
    short = [
        await _said(tier, f"사용자가 '주제{n}' " + topic.format(n=n), 2 + n) for n in range(30)
    ]
    return guitar, long, short


async def test_a_long_instruction_is_never_cut_and_hides_nothing_older(
    data_dir: Path, store: Store
) -> None:
    guitar, long, short = await _p8(data_dir, store)

    text = render_standing(StandingReader(store).instructions(), [], "N")

    lines = text.split("\n")
    assert lines[0] == STANDING_HEADER
    assert sum(len(line) + 1 for line in lines[1:]) <= STANDING_INSTRUCTION_CHARS
    assert "…" not in text
    shown = {int(m[1]) for line in lines[1:] if (m := re.match(r"- \[#(\d+)\] ", line))}
    note = lines[-1] if lines[-1].startswith("(") else ""
    named = {int(n) for n in re.findall(r"#(\d+)", note)}
    # The older one past the long line is still in the prompt.
    assert guitar in shown
    # Every instruction is on its line, or named in the note: none goes unseen.
    assert shown | named == {guitar, long, *short}
    assert not shown & named
    for line in lines[1:]:
        if line.startswith(f"- [#{long}] "):
            assert line.endswith(LAST_STEP)


@pytest.mark.parametrize("cut", [3, 400])
def test_the_note_naming_what_was_cut_stays_within_the_cap(cut: int) -> None:
    """With hundreds of lines cut, a note naming all of them was longer than the
    ceiling itself (review round 1, minor 9): it names the first ones, then how many
    more."""
    cap = 300
    ids = list(range(1, 7 + cut))
    lines = [f"- [#{n}] " + "가" * 40 for n in ids]

    shown = within(lines, cap, ids=ids)

    assert sum(len(line) + 1 for line in shown) <= cap
    assert shown[:-1] == lines[: len(shown) - 1], "from the top"
    note = shown[-1]
    assert note.startswith("(자리가 모자라 줄을 싣지 못한 지시")
    named = [int(n) for n in re.findall(r"#(\d+)", note)]
    shown_ids = [int(re.match(r"- \[#(\d+)\]", line).group(1)) for line in shown[:-1]]
    assert named == [n for n in ids if n not in shown_ids][: len(named)]
    if len(named) < len(ids) - len(shown_ids):
        assert f"외 {len(ids) - len(shown_ids) - len(named)}개" in note


async def test_the_wake_cuts_the_same_way(data_dir: Path, store: Store) -> None:
    guitar, long, short = await _p8(data_dir, store)

    block = _instructions_block(T0 + timedelta(hours=2), store)

    assert f"[#{guitar}]" in block
    assert f"#{long}" in block.split("\n")[-1]


async def test_the_wake_orders_instructions_by_when_they_were_said(
    data_dir: Path, store: Store
) -> None:
    """#25 and #26 restored by the owner at 16:07 do not go above #29, said at 16:06."""
    tier = curated.CuratedMemory(data_dir, store)
    guitar = await _said(tier, "기타 사이트를 띄워달라고 하면 start.command 를 연다.", 0)
    name = await _said(tier, "사용자를 '대현 님'으로 부른다.", 2)
    for entry in (guitar, name):
        await tier.set_status(entry, "retired", reason="unverified: unsupported", by="session",
                              now=T0 + timedelta(minutes=4))
    newest = await _said(tier, "요체로 말한다.", 6)
    for n, entry in enumerate((guitar, name)):
        await tier.set_status(entry, "active", reason="owner_restore", by="owner",
                              now=T0 + timedelta(minutes=7, seconds=50 + n))

    block = _instructions_block(T0 + timedelta(hours=1), store)

    order = [int(n) for n in re.findall(r"^- \[#(\d+)\]", block, flags=re.MULTILINE)]
    assert order == [newest, name, guitar]


async def test_recall_labels_an_instruction_as_one(data_dir: Path, store: Store) -> None:
    tier = curated.CuratedMemory(data_dir, store)
    entry = await _said(tier, "기타 연습 사이트를 띄워달라고 하면 start.command 를 연다.", 0)
    fact = await tier.add("기타 연습 사이트는 로컬에서 돈다.", origin="owner",
                          session_kind="voice", modality="voice", now=T0)
    tool = OwnerRecall(MemoryRecall(store, None, now=T0 + timedelta(hours=1), data_dir=data_dir))

    found = await tool.run({"query": "기타 연습 사이트"})

    assert f"[지시 #{entry}]" in found
    assert f"[사실 #{fact}]" in found
