"""Standing instructions are ordered by when the owner said them (docs/adr/0028,
corrections of 2027-01-01).

The header tells the model the upper line wins, so the order is the precedence.
It used to be `updated_at`, which a promote, an admin restore and a rebuild all
move: an older instruction came back above the one that corrected it.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from daemon import clock
from daemon.memory import curated
from daemon.memory.standing import StandingReader
from daemon.memory.store import Store

T0 = datetime(2026, 12, 31, 16, 0, tzinfo=UTC)
LOOPBACK = "http://127.0.0.1"


@pytest.fixture
def store(db: Any) -> Store:
    return Store(db)


@pytest.fixture
def tier(data_dir: Path, store: Store) -> curated.CuratedMemory:
    return curated.CuratedMemory(data_dir, store)


@pytest.fixture(autouse=True)
def later(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clock, "now", lambda: T0 + timedelta(hours=3))
    # `rebuild` stamps what it restores with its own import of the clock.
    monkeypatch.setattr(curated, "clock_now", lambda: T0 + timedelta(hours=3))


async def said(tier: curated.CuratedMemory, body: str, at: datetime, **kw: Any) -> int:
    return await tier.add(body, kind="instruction", origin="owner", session_kind="voice",
                          modality="voice", route="remember", session_id="v", observed_at=at,
                          now=at, **kw)


def injected(store: Store) -> list[int | None]:
    return [item.entry_id for item in StandingReader(store).instructions()]


async def test_a_restored_instruction_does_not_outrank_one_said_after_it(
    data_dir: Path, store: Store, tier: curated.CuratedMemory
) -> None:
    """The live case: #25 (16:00) and #26 (16:02) were withdrawn by a pass, #29 was
    said at 16:06, and the owner restored the two at 16:07."""
    guitar = await said(tier, "기타 연습 사이트를 띄워달라고 하면 start.command 를 연다.", T0)
    name = await said(tier, "사용자를 '대현 님'으로 부른다.", T0 + timedelta(minutes=2))
    for entry in (guitar, name):
        await tier.set_status(entry, "retired", reason="unverified: unsupported", by="session",
                              now=T0 + timedelta(minutes=4))
    newest = await said(tier, "요체로 말한다.", T0 + timedelta(minutes=6))
    for n, entry in enumerate((guitar, name)):
        await tier.set_status(entry, "active", reason="owner_restore", by="owner",
                              now=T0 + timedelta(minutes=7, seconds=50 + n))

    assert injected(store) == [newest, name, guitar]
    assert curated.read_core(data_dir).instructions == [
        "요체로 말한다.",
        "사용자를 '대현 님'으로 부른다.",
        "기타 연습 사이트를 띄워달라고 하면 start.command 를 연다.",
    ]


async def test_an_instruction_confirmed_since_goes_above_one_said_before_that(
    data_dir: Path, store: Store, tier: curated.CuratedMemory
) -> None:
    """Ordered by the later of when it was said and when it was last said again
    (review round 1, minor 3): in the prompt, in core.md and in the wake block."""
    from daemon.proactivity.wake_context import _instructions_block

    older = await said(tier, "요체로 말한다.", T0)
    newer = await said(tier, "사용자를 대현 님이라고 부른다.", T0 + timedelta(minutes=1))
    await tier.confirm(older, [1], T0 + timedelta(minutes=5), now=T0 + timedelta(minutes=5))

    assert injected(store) == [older, newer]
    assert curated.read_core(data_dir).instructions == [
        "요체로 말한다.", "사용자를 대현 님이라고 부른다."]
    block = _instructions_block(T0 + timedelta(hours=1), store)
    assert block.index("요체로 말한다.") < block.index("대현 님")


async def test_a_promoted_older_instruction_stays_below_the_newer_one(
    store: Store, tier: curated.CuratedMemory
) -> None:
    older = await said(tier, "다나까체로 말한다.", T0, status="pending")
    newer = await said(tier, "요체로 말한다.", T0 + timedelta(minutes=30))
    assert await tier.promote(older, now=T0 + timedelta(hours=1))

    assert injected(store) == [newer, older]


async def test_a_partial_rebuild_puts_an_instruction_back_where_the_file_has_it(
    data_dir: Path, store: Store, tier: curated.CuratedMemory
) -> None:
    oldest = "다나까체로 말한다."
    await said(tier, oldest, T0)
    middle = await said(tier, "반말로 말한다.", T0 + timedelta(minutes=30))
    newest = await said(tier, "요체로 말한다.", T0 + timedelta(hours=1))
    store.conn.execute("DELETE FROM memory_entries WHERE id NOT IN (?, ?)", (middle, newest))
    store.conn.commit()

    curated.rebuild(data_dir, store)

    assert [item.content for item in StandingReader(store).instructions()] == [
        "요체로 말한다.", "반말로 말한다.", oldest,
    ]


async def test_a_rebuild_into_an_empty_mirror_keeps_the_files_order(
    data_dir: Path, store: Store, tier: curated.CuratedMemory
) -> None:
    await said(tier, "다나까체로 말한다.", T0)
    await said(tier, "요체로 말한다.", T0 + timedelta(hours=1))
    store.conn.execute("DELETE FROM memory_entries")
    store.conn.commit()

    curated.rebuild(data_dir, store)

    assert [item.content for item in StandingReader(store).instructions()] == [
        "요체로 말한다.", "다나까체로 말한다.",
    ]


def test_admin_restore_of_an_instruction_its_replacement_still_holds_is_a_409(
    tmp_path: Path,
) -> None:
    """"다나까 말고 요체로" replaced the first with the second. Clicking "back" on the
    first would put both in force; the owner is told which one is in the way."""
    from daemon.app import DB_FILENAME, create_app
    from daemon.config import Settings

    store = Store.open(tmp_path / DB_FILENAME)
    try:
        tier = curated.CuratedMemory(tmp_path, store)
        old = asyncio.run(said(tier, "다나까체로 말한다.", T0))
        new = asyncio.run(said(tier, "요체로 말한다.", T0 + timedelta(minutes=30), supersedes=old))
    finally:
        store.close()
    before = (tmp_path / "memory" / "core.md").read_bytes()
    app = create_app(Settings(_env_file=None, data_dir=tmp_path, provider="ollama"))
    app.state.catchup_lock = asyncio.Lock()
    client = TestClient(app, base_url=LOOPBACK)

    response = client.post(f"/admin/api/memory/{old}/status", json={"status": "active"})

    assert response.status_code == 409
    assert response.json()["detail"].startswith(
        f"fact {old} was replaced by fact {new}, which is still active."
    )
    assert (tmp_path / "memory" / "core.md").read_bytes() == before
    # The way out it names works.
    assert client.post(f"/admin/api/memory/{new}/status", json={"status": "retired"}).is_success
    assert client.post(f"/admin/api/memory/{old}/status", json={"status": "active"}).is_success
