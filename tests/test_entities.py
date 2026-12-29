"""Entity notes: the graph, the wiki links, and the fact that a model names files."""

from __future__ import annotations

import asyncio
import fcntl
import json
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from daemon.memory import entities
from daemon.memory.store import Store

NOW = datetime(2026, 8, 3, 7, 14, tzinfo=UTC)


@pytest.fixture
def notes(data_dir: Path, db: Any) -> entities.EntityNotes:
    return entities.EntityNotes(data_dir, Store(db))


# --- a model chooses these filenames ----------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "../../persona/seed.md",
        "../seed",
        "memory/log/2026-08-03",
        "a\\b",
        "..",
        ".",
        ".hidden",
        "",
        "   ",
        "nul\x00byte",
        "bell\x07",
        "가" * 200,
    ],
)
def test_a_name_that_is_really_a_path_is_refused(name: str) -> None:
    """The name comes out of a model. `data/persona/seed.md` is human-owned and code
    must never write to it (non-negotiable 5), so this is that contract's front
    door."""
    with pytest.raises(entities.UnsafeName):
        entities.safe_name(name)


def test_the_boundary_is_checked_as_well_as_the_blocklist(data_dir: Path) -> None:
    """`safe_name` enumerates what is dangerous; `note_path` states what is
    allowed. Only the second is exhaustive, so it has to be reachable."""
    assert entities.note_path(data_dir, "지현").parent == entities.entities_dir(data_dir)


async def test_an_unsafe_name_never_reaches_the_filesystem(
    notes: entities.EntityNotes, data_dir: Path
) -> None:
    seed = data_dir / "persona" / "seed.md"
    seed.write_text("사람이 쓴 것", encoding="utf-8")

    with pytest.raises(entities.UnsafeName):
        await notes.note("../../persona/seed", "덮어쓰기 시도", now=NOW)

    assert seed.read_text(encoding="utf-8") == "사람이 쓴 것"


def test_a_name_is_normalised_so_one_person_is_one_note() -> None:
    """macOS stores NFD. The same Korean name typed one way and produced by a model
    the other way is a different byte string, and would become two notes."""
    decomposed = unicodedata.normalize("NFD", "지현")
    assert decomposed != "지현"  # guard: the fixture is actually testing something
    assert entities.safe_name(decomposed) == "지현"


# --- the note ---------------------------------------------------------------


async def test_a_note_is_created_with_a_header_and_a_dated_section(
    notes: entities.EntityNotes, data_dir: Path
) -> None:
    await notes.note("지현", "연희동 카페에서 만났다고 했다", kind="person", now=NOW)

    text = entities.note_path(data_dir, "지현").read_text(encoding="utf-8")
    assert text.startswith("# 지현")
    assert "person" in text
    assert "## 2026-08-03" in text
    assert "연희동 카페에서 만났다고 했다" in text


async def test_a_second_pass_appends_rather_than_rewrites(
    notes: entities.EntityNotes, data_dir: Path
) -> None:
    await notes.note("지현", "처음 들은 이야기", now=NOW)
    await notes.note("지현", "나중에 들은 이야기", now=NOW)

    text = entities.note_path(data_dir, "지현").read_text(encoding="utf-8")
    assert "처음 들은 이야기" in text
    assert "나중에 들은 이야기" in text
    assert text.count("# 지현") == 1


async def test_the_note_is_owner_only(notes: entities.EntityNotes, data_dir: Path) -> None:
    await notes.note("지현", "사적인 내용", now=NOW)
    mode = entities.note_path(data_dir, "지현").stat().st_mode & 0o777
    assert mode == 0o600


async def test_links_are_written_inline_so_obsidian_renders_the_graph(
    notes: entities.EntityNotes, data_dir: Path
) -> None:
    await notes.note("지현", "카페에서 만났다", links=("연희동",), now=NOW)

    text = entities.note_path(data_dir, "지현").read_text(encoding="utf-8")
    assert "[[연희동]]" in text
    assert entities.links_in(text) == ["연희동"]


async def test_a_link_already_in_the_body_is_not_repeated(
    notes: entities.EntityNotes, data_dir: Path
) -> None:
    await notes.note("지현", "[[연희동]] 카페에서 만났다", links=("연희동",), now=NOW)

    text = entities.note_path(data_dir, "지현").read_text(encoding="utf-8")
    assert text.count("[[연희동]]") == 1


def test_an_obsidian_alias_does_not_become_an_entity() -> None:
    """`[[name|shown]]` links to `name`; parsing the display text would invent an
    entity nobody mentioned."""
    assert entities.links_in("[[연희동|우리 동네]] 에 갔다") == []


# --- the mirror -------------------------------------------------------------


async def test_the_graph_counts_mentions_and_links(notes: entities.EntityNotes) -> None:
    await notes.note("지현", "처음", kind="person", links=("연희동",), now=NOW)
    await notes.note("지현", "두 번째", now=NOW)

    graph = dict((name, (count, linked)) for name, count, linked in notes.graph())
    assert graph["지현"][0] == 2
    assert graph["지현"][1] == ["연희동"]
    # The link reads from the other end too, without 연희동 having earned a note.
    assert graph["연희동"][1] == ["지현"]


async def test_a_linked_entity_gets_a_row_but_no_note(
    notes: entities.EntityNotes, data_dir: Path
) -> None:
    """Creating a note for every mentioned name would fill the graph with stubs."""
    await notes.note("지현", "카페에서 만났다", links=("연희동",), now=NOW)

    assert not entities.note_path(data_dir, "연희동").exists()
    assert any(name == "연희동" for name, _, _ in notes.graph())


async def test_a_kind_learned_once_survives_a_later_mention(
    notes: entities.EntityNotes, db: Any
) -> None:
    await notes.note("지현", "처음", kind="person", now=NOW)
    await notes.note("지현", "두 번째", now=NOW)

    row = Store(db).entity_by_name("지현")
    assert row is not None
    assert row["kind"] == "person"


async def test_an_unsafe_link_is_dropped_not_fatal(
    notes: entities.EntityNotes, db: Any
) -> None:
    """One bad name out of a model must not lose the whole reflection pass."""
    await notes.note("지현", "카페에서 만났다", links=("연희동", "../../etc/passwd"), now=NOW)

    names = {name for name, _, _ in notes.graph()}
    assert names == {"지현", "연희동"}


async def test_a_self_link_is_dropped(notes: entities.EntityNotes) -> None:
    await notes.note("지현", "혼잣말", links=("지현",), now=NOW)
    graph = dict((name, linked) for name, _, linked in notes.graph())
    assert graph["지현"] == []


# --- write order and rebuild ------------------------------------------------


async def test_a_failed_note_write_leaves_the_mirror_untouched(
    notes: entities.EntityNotes, monkeypatch: pytest.MonkeyPatch, db: Any
) -> None:
    def boom(*_: object, **__: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(entities, "_append_blocking", boom)

    with pytest.raises(OSError):
        await notes.note("지현", "기록 실패", now=NOW)

    assert Store(db).entity_by_name("지현") is None


async def test_the_mirror_rebuilds_from_the_notes(
    notes: entities.EntityNotes, data_dir: Path, db: Any
) -> None:
    await notes.note("지현", "처음", kind="person", links=("연희동",), now=NOW)
    await notes.note("지현", "두 번째", now=NOW)

    store = Store(db)
    store.conn.executescript("DELETE FROM entity_links; DELETE FROM entities;")
    store.conn.commit()

    assert entities.rebuild(data_dir, store) == 1  # one note file on disk

    row = store.entity_by_name("지현")
    assert row is not None
    assert row["mention_count"] == 2  # two dated sections
    assert [other["name"] for other in store.links_for(int(row["id"]))] == ["연희동"]


async def test_rebuilding_twice_does_not_double_the_count(
    notes: entities.EntityNotes, data_dir: Path, db: Any
) -> None:
    """The count is implied by the sections, so a rebuild that incremented would
    inflate it on every run."""
    await notes.note("지현", "처음", now=NOW)
    await notes.note("지현", "두 번째", now=NOW)

    store = Store(db)
    entities.rebuild(data_dir, store)
    entities.rebuild(data_dir, store)

    row = store.entity_by_name("지현")
    assert row is not None
    assert row["mention_count"] == 2


def test_rebuilding_with_no_notes_is_zero(data_dir: Path, db: Any) -> None:
    assert entities.rebuild(data_dir, Store(db)) == 0


def test_a_note_with_a_torn_tail_still_reads(data_dir: Path, db: Any) -> None:
    """The note is the source of truth, so a write cut mid-record must not make the
    whole file unreadable - the same reason `log.read` decodes with replacement."""
    path = entities.entities_dir(data_dir) / "지현.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    torn = "# 지현\n\n## 2026-08-03\n연희동에서 \xed\xa0"
    path.write_bytes(torn.encode("utf-8", "surrogatepass"))

    assert entities.rebuild(data_dir, Store(db)) == 1


# --- kinds ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "kind"),
    [
        ("dog", "pet"),
        ("강아지", "pet"),
        ("Company", "organization"),
        ("회사", "organization"),
        ("사람", "person"),
        (" person ", "person"),
        ("self", "self"),
        ("assistant", "assistant"),
        ("widget", "topic"),
        ("", None),
        (None, None),
    ],
)
def test_dog_kind_normalises_to_pet(raw: str | None, kind: str | None) -> None:
    assert entities.normalize_kind(raw) == kind


def test_the_vocabulary_is_the_eight_kinds() -> None:
    assert entities.ENTITY_KINDS == {
        "person", "pet", "organization", "project", "place", "topic", "self", "assistant",
    }


def test_self_and_assistant_not_proactive_eligible() -> None:
    def eligible(kind: str | None) -> bool:
        return entities.proactive_eligible(kind, "Mong", owner_names=(), assistant_names=())

    for kind in ("self", "assistant", "place"):
        assert not eligible(kind)
    for kind in ("person", "pet", "organization", "project", "topic", None):
        assert eligible(kind)


async def test_an_entity_can_be_re_kinded(notes: entities.EntityNotes, db: Any) -> None:
    store = Store(db)
    entity_id = await notes.note("Mong", "산책을 좋아한다", kind="person", now=NOW)

    store.set_entity_kind(entity_id, "pet")

    assert store.entity_by_name("Mong")["kind"] == "pet"
    with pytest.raises(ValueError):
        store.set_entity_kind(entity_id, "dog")


async def test_a_reserved_kind_or_a_specific_one_is_not_lost_to_a_later_guess(
    notes: entities.EntityNotes, db: Any
) -> None:
    """The owner is themselves an entity. One night calling them a `person` must
    not make them a proactive topic again."""
    await notes.note("지현", "본인", kind="self", now=NOW)
    await notes.note("지현", "오늘도", kind="person", now=NOW)
    await notes.note("Mong", "산책", kind="pet", now=NOW)
    await notes.note("Mong", "간식", kind="topic", now=NOW)

    store = Store(db)
    assert store.entity_by_name("지현")["kind"] == "self"
    assert store.entity_by_name("Mong")["kind"] == "pet"


# --- merging duplicates -----------------------------------------------------


async def two_companies(notes: entities.EntityNotes) -> None:
    await notes.note("ACME", "회의 이야기", kind="organization", links=("지현",), now=NOW)
    await notes.note("ACME.io", "계약 이야기", links=("연희동",), now=NOW)


async def test_merge_moves_sections_and_links(
    notes: entities.EntityNotes, data_dir: Path, db: Any
) -> None:
    await two_companies(notes)
    loser_path = entities.note_path(data_dir, "ACME.io")
    before = loser_path.read_text(encoding="utf-8")

    await notes.merge("ACME.io", "ACME", now=NOW)

    winner = entities.note_path(data_dir, "ACME").read_text(encoding="utf-8")
    assert "회의 이야기" in winner
    assert "## merged from ACME.io" in winner
    assert "계약 이야기" in winner
    loser = loser_path.read_text(encoding="utf-8")
    assert loser.startswith(before)  # nothing is deleted
    assert loser.endswith("merged into [[ACME]]\n")

    store = Store(db)
    row = store.entity_by_name("ACME")
    assert sorted(other["name"] for other in store.links_for(row["id"])) == ["연희동", "지현"]
    assert json.loads(row["aliases"]) == ["ACME.io"]
    assert row["mention_count"] == 2
    assert store.entity_by_name("ACME.io")["merged_into"] == row["id"]
    # The other end of the link moved too.
    neighbour = store.entity_by_name("연희동")
    assert [other["name"] for other in store.links_for(neighbour["id"])] == ["ACME"]


async def test_merged_entity_not_listed(notes: entities.EntityNotes, db: Any) -> None:
    await two_companies(notes)
    await notes.merge("ACME.io", "ACME", now=NOW)

    store = Store(db)
    assert "ACME.io" not in {row["name"] for row in store.entities()}
    assert store.count_entities() == len(store.entities())
    later = NOW.replace(year=2027)
    assert "ACME.io" not in {row["name"] for row in store.stale_entities(10, later, later)}


async def test_a_later_mention_of_an_alias_goes_to_the_winner(
    notes: entities.EntityNotes, data_dir: Path, db: Any
) -> None:
    await two_companies(notes)
    await notes.merge("ACME.io", "ACME", now=NOW)
    loser = entities.note_path(data_dir, "ACME.io").read_bytes()

    await notes.note("ACME.io", "새 소식", now=NOW)
    await notes.note("지현", "거기 다닌다", links=("ACME.io",), now=NOW)

    assert entities.note_path(data_dir, "ACME.io").read_bytes() == loser
    assert "새 소식" in entities.note_path(data_dir, "ACME").read_text(encoding="utf-8")
    store = Store(db)
    linked = store.links_for(store.entity_by_name("지현")["id"])
    assert [other["name"] for other in linked] == ["ACME"]


@pytest.mark.parametrize("fresh", [True, False])
async def test_rebuild_does_not_resurrect_a_merged_entity(
    notes: entities.EntityNotes, data_dir: Path, db: Any, fresh: bool
) -> None:
    await two_companies(notes)
    await notes.note("지현", "거기 다닌다", links=("ACME.io",), now=NOW)
    await notes.merge("ACME.io", "ACME", now=NOW)

    store = Store(db)
    if fresh:
        store.conn.executescript("DELETE FROM entity_links; DELETE FROM entities;")
        store.conn.commit()
    entities.rebuild(data_dir, store)

    winner = store.entity_by_name("ACME")
    assert "ACME.io" not in {row["name"] for row in store.entities()}
    assert store.entity_winner("ACME.io")["name"] == "ACME"
    assert json.loads(winner["aliases"]) == ["ACME.io"]
    assert winner["mention_count"] == 2
    assert sorted(o["name"] for o in store.links_for(winner["id"])) == ["연희동", "지현"]


@pytest.mark.parametrize("order", [("A", "B", "C"), ("C", "B", "A")])
async def test_a_chain_of_merges_rebuilds_to_one_winner(
    notes: entities.EntityNotes, data_dir: Path, db: Any, order: tuple[str, str, str]
) -> None:
    """Both directions, because rebuild reads files in name order and must not
    care which pointer it meets first."""
    first, middle, last = order
    for name in order:
        await notes.note(name, f"{name} 이야기", now=NOW)
    await notes.merge(first, middle, now=NOW)
    await notes.merge(middle, last, now=NOW)

    store = Store(db)
    store.conn.executescript("DELETE FROM entity_links; DELETE FROM entities;")
    entities.rebuild(data_dir, store)

    assert [row["name"] for row in store.entities()] == [last]
    assert store.entity_winner(first)["name"] == last
    assert sorted(json.loads(store.entity_by_name(last)["aliases"])) == sorted([first, middle])
    text = entities.note_path(data_dir, last).read_text(encoding="utf-8")
    assert all(f"{name} 이야기" in text for name in order)


async def test_merging_twice_changes_nothing(
    notes: entities.EntityNotes, data_dir: Path
) -> None:
    await two_companies(notes)
    await notes.merge("ACME.io", "ACME", now=NOW)
    paths = [entities.note_path(data_dir, name) for name in ("ACME", "ACME.io")]
    before = [path.read_bytes() for path in paths]

    await notes.merge("ACME.io", "ACME", now=NOW)

    assert [path.read_bytes() for path in paths] == before


async def test_a_merge_interrupted_before_the_pointer_does_not_copy_twice(
    notes: entities.EntityNotes, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await two_companies(notes)

    def boom(*_: object) -> None:
        raise OSError("disk full")

    with monkeypatch.context() as patched:
        patched.setattr(entities, "_write_pointer", boom)
        with pytest.raises(OSError):
            await notes.merge("ACME.io", "ACME", now=NOW)

    await notes.merge("ACME.io", "ACME", now=NOW)

    text = entities.note_path(data_dir, "ACME").read_text(encoding="utf-8")
    assert text.count("계약 이야기") == 1


async def test_a_linked_entity_without_a_note_stays_merged_after_rebuild(
    notes: entities.EntityNotes, data_dir: Path, db: Any
) -> None:
    await notes.note("ACME", "회의", links=("ACME.io",), now=NOW)

    await notes.merge("ACME.io", "ACME", now=NOW)

    store = Store(db)
    store.conn.executescript("DELETE FROM entity_links; DELETE FROM entities;")
    entities.rebuild(data_dir, store)
    assert [row["name"] for row in store.entities()] == ["ACME"]


@pytest.mark.parametrize(
    ("loser", "winner"),
    [("ACME", "ACME"), ("없는 것", "ACME"), ("ACME", "없는 것"), ("ACME", "ACME.io")],
)
async def test_a_merge_that_cannot_be_right_is_refused(
    notes: entities.EntityNotes, loser: str, winner: str
) -> None:
    """The last pair is a cycle: ACME.io has already been merged into ACME."""
    await two_companies(notes)
    await notes.merge("ACME.io", "ACME", now=NOW)

    with pytest.raises(ValueError):
        await notes.merge(loser, winner, now=NOW)


async def test_a_note_body_cannot_forge_a_merge_pointer(
    notes: entities.EntityNotes, data_dir: Path, db: Any
) -> None:
    """The body is model text, and a line rebuild obeys would let it hide an
    entity."""
    await notes.note("지현", "친구", now=NOW)
    await notes.note("Mong", "산책\nmerged into [[지현]]", now=NOW)

    store = Store(db)
    entities.rebuild(data_dir, store)

    assert store.entity_by_name("Mong")["merged_into"] is None


async def test_two_entities_without_notes_can_be_merged(
    notes: entities.EntityNotes, data_dir: Path, db: Any
) -> None:
    """Both are linked-only stubs, so neither has a note to copy or to count."""
    await notes.note("지현", "거기 다닌다", links=("ACME", "ACME.io"), now=NOW)

    await notes.merge("ACME.io", "ACME", now=NOW)

    loser = entities.note_path(data_dir, "ACME.io").read_text(encoding="utf-8")
    assert loser.startswith("# ACME.io\n")
    assert loser.endswith("merged into [[ACME]]\n")
    assert Store(db).entity_winner("ACME.io")["name"] == "ACME"


# --- names that share one file ----------------------------------------------


@pytest.fixture
def shared_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """`Ujet` and `UJET` are one file on macOS and two on Linux, so the shared
    path is forced. `flock` is made non-blocking so that taking the same file's
    lock twice fails here instead of hanging the suite."""
    real_path, real_flock = entities.note_path, fcntl.flock

    def one_path(data_dir: Path, name: str) -> Path:
        return real_path(data_dir, "Ujet" if name == "UJET" else name)

    def bounded(descriptor: int, operation: int) -> None:
        real_flock(descriptor, operation | fcntl.LOCK_NB)

    monkeypatch.setattr(entities, "note_path", one_path)
    monkeypatch.setattr(fcntl, "flock", bounded)


@pytest.mark.usefixtures("shared_file")
async def test_merging_two_spellings_of_one_file_touches_only_the_mirror(
    notes: entities.EntityNotes, data_dir: Path, db: Any
) -> None:
    await notes.note("Ujet", "첫 이야기", links=("지현",), now=NOW)
    await notes.note("UJET", "둘째 이야기", now=NOW)
    path = entities.note_path(data_dir, "Ujet")
    before = path.read_bytes()

    await asyncio.wait_for(notes.merge("Ujet", "UJET", now=NOW), timeout=5)

    assert path.read_bytes() == before  # no copy, and above all no pointer
    store = Store(db)
    assert store.entity_winner("Ujet")["name"] == "UJET"
    assert store.entity_by_name("UJET")["mention_count"] == 2

    entities.rebuild(data_dir, store)  # over the database: the winner keeps its name

    assert {row["name"] for row in store.entities()} == {"UJET", "지현"}
    assert store.entity_by_name("UJET")["mention_count"] == 2


@pytest.mark.usefixtures("shared_file")
async def test_a_shared_file_rebuilds_as_one_entity_under_its_stem(
    notes: entities.EntityNotes, data_dir: Path, db: Any
) -> None:
    await notes.note("Ujet", "첫 이야기", now=NOW)
    await notes.note("UJET", "둘째 이야기", now=NOW)
    await notes.note("지현", "거기 다닌다", links=("UJET",), now=NOW)
    await asyncio.wait_for(notes.merge("Ujet", "UJET", now=NOW), timeout=5)

    store = Store(db)
    store.conn.executescript("DELETE FROM entity_links; DELETE FROM entities;")
    entities.rebuild(data_dir, store)

    assert {row["name"] for row in store.entities()} == {"Ujet", "지현"}
    linked = store.links_for(store.entity_by_name("지현")["id"])
    assert [other["name"] for other in linked] == ["Ujet"]


@pytest.mark.usefixtures("shared_file")
async def test_two_note_less_spellings_get_no_pointer(
    notes: entities.EntityNotes, data_dir: Path, db: Any
) -> None:
    await notes.note("지현", "거기 다닌다", links=("Ujet", "UJET"), now=NOW)

    await asyncio.wait_for(notes.merge("Ujet", "UJET", now=NOW), timeout=5)

    assert not entities.note_path(data_dir, "Ujet").exists()
    assert Store(db).entity_winner("Ujet")["name"] == "UJET"


# --- the owner and the assistant, by name -----------------------------------


@pytest.mark.parametrize(
    "name", ["민수", "민수 님", "민수님", "MINSU", "minsu", "벨라", "bella"]
)
def test_the_owner_and_assistant_are_ineligible_whatever_their_kind(name: str) -> None:
    for kind in (None, "person", "topic"):
        assert not entities.proactive_eligible(
            kind,
            name,
            owner_names=("Minsu", "민수 님"),
            assistant_names=("벨라", "Bella"),
        )


def test_unset_names_match_nobody() -> None:
    assert entities.proactive_eligible(
        "person", "지현", owner_names=("", " 님"), assistant_names=()
    )


async def test_self_stays_ineligible_after_a_rebuild(
    notes: entities.EntityNotes, data_dir: Path, db: Any
) -> None:
    await notes.note("민수", "본인", kind="self", now=NOW)
    store = Store(db)
    store.conn.executescript("DELETE FROM entity_links; DELETE FROM entities;")
    entities.rebuild(data_dir, store)

    row = store.entity_by_name("민수")
    assert row["kind"] is None
    assert not entities.proactive_eligible(
        row["kind"], row["name"], owner_names=("민수",), assistant_names=()
    )


async def test_a_retry_naming_another_winner_is_refused(
    notes: entities.EntityNotes, data_dir: Path, db: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pointer was written and the mirror was not. The file already says
    where the note went."""
    await two_companies(notes)
    await notes.note("다른 곳", "이야기", now=NOW)
    store = Store(db)

    def boom(*_: object, **__: object) -> None:
        raise OSError("disk full")

    with monkeypatch.context() as patched:
        patched.setattr(Store, "merge_entities", boom)
        with pytest.raises(OSError):
            await notes.merge("ACME.io", "ACME", now=NOW)

    with pytest.raises(ValueError):
        await notes.merge("ACME.io", "다른 곳", now=NOW)
    assert store.entity_by_name("ACME.io")["merged_into"] is None

    await notes.merge("ACME.io", "ACME", now=NOW)
    assert store.entity_winner("ACME.io")["name"] == "ACME"


def test_alias_of_the_owner_is_not_eligible() -> None:
    assert not entities.proactive_eligible(
        "person",
        "Daehyun",
        owner_names=("김대현",),
        assistant_names=(),
        aliases=["김대현"],
    )
    assert entities.proactive_eligible(
        "person", "지현", owner_names=("김대현",), assistant_names=(), aliases=["Jihyun"]
    )
