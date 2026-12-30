"""Entity notes: `memory/entities/{name}.md` and their mirror in `entities`.

The other half of layer 3 in docs/PLAN.md 4.1. The log says what was said; these
say what is known about a person, a place, a project. Wiki-linked with `[[name]]`
so Obsidian and Logseq render the graph for free - that is the whole reason the
link syntax is what it is, and why links live inline in the prose rather than in a
separate section: a note that is appended to can keep its links, whereas a
trailing "related" block would have to be rewritten on every pass.

A duplicate is **merged, never deleted**: the loser's note is copied under the
winner's and the loser's file stays, ending in `merged into [[winner]]`. That line
is what lets `rebuild` keep the two merged after the database is gone, so only
`merge` may write it - `render_section` defuses the same words in model text.

Notes are **appended**, never rewritten. One dated section per reflection pass, so
the file reads as a history and a torn write costs the last section rather than the
note. Same shape, and the same fsync, as `log.append`.

## Names become filenames, so names are checked

The name comes out of a model. Left alone, `../../persona/seed.md` would be a path
this module writes to - which is non-negotiable 5 with extra steps. `safe_name`
rejects anything that is not a plain file name, and `note_path` then verifies the
resolved path is still inside the entities directory. Two checks rather than one
because the first is a blocklist and the second is a boundary, and only the second
is exhaustive.
"""

from __future__ import annotations

import asyncio
import fcntl
import logging
import os
import re
import unicodedata
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

from daemon.clock import now as clock_now
from daemon.fs import open_private_append, secure_dir
from daemon.memory import log
from daemon.memory.store import ENTITY_KINDS, Store

logger = logging.getLogger(__name__)

ENTITIES_SUBDIR = Path("memory") / "entities"

LINK_RE = re.compile(r"\[\[([^\[\]|]+?)\]\]")
"""A wiki link. `|` is excluded so an Obsidian alias (`[[name|shown]]`) does not
parse the display text as an entity name."""

_SECTION_RE = re.compile(r"^## (\d{4}-\d{2}-\d{2})$")

_POINTER_RE = re.compile(r"^merged into \[\[([^\[\]|]+)\]\]$")

_KIND_SYNONYMS = {
    "사람": "person",
    "human": "person",
    "dog": "pet",
    "cat": "pet",
    "animal": "pet",
    "강아지": "pet",
    "고양이": "pet",
    "반려동물": "pet",
    "company": "organization",
    "organisation": "organization",
    "team": "organization",
    "school": "organization",
    "회사": "organization",
    "조직": "organization",
    "프로젝트": "project",
    "장소": "place",
    "location": "place",
    "city": "place",
    "주제": "topic",
}
"""The words a model has for the eight kinds. The Korean four are the ones the
reflection prompt itself used before it listed the vocabulary."""

_NOT_PROACTIVE = frozenset({"self", "assistant", "place"})

MAX_NAME_BYTES = 160
"""Filesystem name limits are per-byte (255 on ext4/APFS) and Korean is three
bytes a character, so a character count would not bound the filename. 160 leaves
room for the `.md` and for a name to stay readable."""

_FORBIDDEN = {".", ".."}


class UnsafeName(ValueError):
    """The model produced something that must not become a path."""


def safe_name(name: str) -> str:
    """The entity name, or raise. Never returns something with a path in it.

    Unicode is normalised to NFC first: on macOS the filesystem stores NFD, so
    `지현` typed one way and produced by a model the other way are different byte
    strings and would become two notes about one person.
    """
    cleaned = unicodedata.normalize("NFC", name).strip()
    if not cleaned:
        raise UnsafeName("empty entity name")
    if cleaned in _FORBIDDEN:
        raise UnsafeName(f"reserved name {cleaned!r}")
    if "/" in cleaned or "\\" in cleaned or "\x00" in cleaned:
        raise UnsafeName(f"path separator in entity name {cleaned!r}")
    if any(unicodedata.category(char) == "Cc" for char in cleaned):
        raise UnsafeName("control character in entity name")
    if cleaned.startswith("."):
        # A dotfile would be invisible in the very tool this exists to feed.
        raise UnsafeName(f"entity name may not start with a dot: {cleaned!r}")
    if len(cleaned.encode("utf-8")) > MAX_NAME_BYTES:
        raise UnsafeName(f"entity name too long ({cleaned[:20]}...)")
    return cleaned


def _same_note(one: Path, other: Path) -> bool:
    """Do two names' notes land in one file? `Ujet` and `UJET` do on macOS, whose
    filesystem ignores case. With neither file there yet the filesystem cannot
    be asked, so case-folded paths stand in: writing one would create the other.
    """
    if one.exists() or other.exists():
        return one.exists() and other.exists() and os.path.samefile(one, other)
    return str(one.resolve()).casefold() == str(other.resolve()).casefold()


def entities_dir(data_dir: Path) -> Path:
    return data_dir / ENTITIES_SUBDIR


def note_path(data_dir: Path, name: str) -> Path:
    """Where this entity's note lives. Raises `UnsafeName` if that is anywhere
    other than directly inside the entities directory.

    The boundary check is not redundant with `safe_name`: that one enumerates what
    is known to be dangerous, this one states what is allowed. A symlink, a name
    with a Unicode form the blocklist did not anticipate, or a future edit to the
    blocklist all land here.
    """
    directory = entities_dir(data_dir)
    candidate = directory / f"{safe_name(name)}.md"
    resolved_dir = directory.resolve()
    if candidate.resolve().parent != resolved_dir:
        raise UnsafeName(f"entity note would land outside {resolved_dir}")
    return candidate


# --- kinds ------------------------------------------------------------------


def normalize_kind(raw: str | None) -> str | None:
    """One of `ENTITY_KINDS`, or None when nothing was said. A word this does not
    know is a `topic`: the column must stay inside the vocabulary."""
    word = (raw or "").strip().lower()
    if not word:
        return None
    word = _KIND_SYNONYMS.get(word, word)
    return word if word in ENTITY_KINDS else "topic"


def proactive_eligible(
    kind: str | None,
    name: str,
    *,
    owner_names: Iterable[str],
    assistant_names: Iterable[str],
    aliases: Iterable[str] = (),
) -> bool:
    """May this entity be raised unprompted. The owner, the assistant and places
    are not things to ask after. An unclassified one still may be.

    The owner and the assistant are recognised by **name** as well as by kind,
    because `kind` lives only in sqlite and a rebuild from the notes comes back
    without it. The names are settings (`owner_name`, `owner_address_form`, the
    assistant's name and wake aliases), so nothing written in a note decides
    this. `place` has no such backstop and is lost with the database.

    `aliases` are the names merged into this one: a merged owner note goes by the
    other spelling and is still the owner.
    """
    if kind in _NOT_PROACTIVE:
        return False
    reserved = {_bare_name(other) for other in (*owner_names, *assistant_names)} - {""}
    return all(_bare_name(known) not in reserved for known in (name, *aliases))


def _bare_name(name: str) -> str:
    """For comparing names: "Minsu 님" and "minsu" are one person."""
    folded = unicodedata.normalize("NFC", name).strip().casefold()
    return folded.removesuffix("님").strip()


# --- rendering / parsing ----------------------------------------------------


def render_header(name: str, kind: str | None) -> str:
    """The first lines of a new note. `kind` is prose here *and* a column; the
    column is what anything reads, the prose is for the human browsing the graph.
    """
    what = f"\n{kind}\n" if kind else ""
    return f"# {name}\n{what}"


def render_section(date: str, body: str, links: tuple[str, ...] = ()) -> str:
    """One dated section, newline-terminated.

    Links are appended to the body rather than woven into it because this text
    comes from a model: rewriting its sentences to inject `[[...]]` would mean
    guessing where a name appears, and guessing wrong reads as a typo in the
    user's own memory.
    """
    trailing = ""
    mentioned = [f"[[{name}]]" for name in links if f"[[{name}]]" not in body]
    if mentioned:
        trailing = "\n\n" + " · ".join(mentioned)
    # Quoted, so model text can never be read back as a merge pointer.
    text = "\n".join(
        f"> {line}" if _POINTER_RE.match(line.rstrip()) else line
        for line in body.strip().split("\n")
    )
    return f"## {date}\n{text}{trailing}\n"


def links_in(text: str) -> list[str]:
    """Entity names this text links to, in order, deduplicated."""
    return list(dict.fromkeys(match.strip() for match in LINK_RE.findall(text)))


def sections_in(text: str) -> list[str]:
    """The dates of each section, which is how many times this note was written
    to - the only reconstruction of `mention_count` the markdown allows."""
    return [match[1] for line in text.split("\n") if (match := _SECTION_RE.match(line.rstrip()))]


def merged_into(text: str) -> str | None:
    """The name a merged note points at, or None for a live one."""
    for line in text.split("\n"):
        if match := _POINTER_RE.match(line.rstrip()):
            return match[1]
    return None


# --- writing ----------------------------------------------------------------


class EntityNotes:
    """Appends to entity notes and mirrors them. Owns the write order."""

    def __init__(self, data_dir: Path, store: Store) -> None:
        self._data_dir = data_dir
        self._store = store

    async def note(
        self,
        name: str,
        body: str,
        *,
        kind: str | None = None,
        links: tuple[str, ...] = (),
        date: str | None = None,
        now: datetime | None = None,
    ) -> int:
        """Append one observation about `name`, returning the entity's row id.

        `date` is the day the note is *about*, defaulting to today. Reflection
        passes the day it read, which matters as soon as anything catches up on
        history: without it, a first run over three months of log stamps every
        section with the date of the run and the note stops reading as a history.

        Markdown first, then the mirror (non-negotiable 1). A failure after the
        append leaves a note the mirror has not counted, which `rebuild` repairs;
        the reverse would leave a row pointing at a section that does not exist.

        Links are recorded in both directions in the mirror and written inline in
        the markdown, but linked entities do **not** get notes of their own here.
        Creating a note for every name mentioned would fill the graph with empty
        stubs; a name earns a note when reflection has something to say about it.
        Such a stub row's `file` therefore names where its note *would* live, which
        is deterministic from the name - so nothing has to be updated if it later
        earns one.

        A name that has been merged away is an alias: the note, and any link to
        it, goes to the winner.
        """
        moment = now or clock_now()
        canonical = self._resolve(safe_name(name))
        path = note_path(self._data_dir, canonical)
        kind = normalize_kind(kind)
        section_date = date or log.local_date(moment)
        is_new = not path.exists()
        header = render_header(canonical, kind) if is_new else ""
        section = render_section(section_date, body, links)

        await asyncio.to_thread(_append_blocking, path, header, section)

        entity_id = self._store.upsert_entity(
            name=canonical,
            kind=kind,
            file=path.relative_to(self._data_dir).as_posix(),
            now=moment,
        )
        for other in links:
            try:
                other_name = self._resolve(safe_name(other))
            except UnsafeName as exc:
                logger.warning("entities: dropping link (%s)", exc)
                continue
            if other_name == canonical:
                continue
            other_id = self._store.upsert_entity(
                name=other_name,
                kind=None,
                file=note_path(self._data_dir, other_name)
                .relative_to(self._data_dir)
                .as_posix(),
                now=moment,
            )
            self._store.link_entities(entity_id, other_id)
        return entity_id

    async def merge(self, loser: str, winner: str, *, now: datetime) -> None:
        """Fold `loser` into `winner`: files first, then the mirror.

        The loser's note is appended to the winner's under `## merged from
        {loser}` and the loser's file is kept, with a pointer line. Safe to run
        again after a failure part-way, and a no-op once done. Raises ValueError
        for a merge that cannot be right: an unknown name, a name into itself, a
        loop, or a loser already merged somewhere else - in the mirror, or by
        the pointer in its file.

        Two names that share one file (`_same_note`) are merged in the mirror
        only: there is nothing to copy, and a pointer would hide the winner too.
        Locking that file twice would also never return.
        """
        loser_row = self._store.entity_by_name(safe_name(loser))
        winner_row = self._store.entity_winner(safe_name(winner))
        if loser_row is None or winner_row is None:
            raise ValueError(f"no such entity: {loser if loser_row is None else winner}")
        if int(loser_row["id"]) == int(winner_row["id"]):
            raise ValueError(f"cannot merge {loser!r} into itself")
        if loser_row["merged_into"] is not None:
            done = self._store.entity_winner(loser_row["name"])
            if int(done["id"]) == int(winner_row["id"]):
                return
            raise ValueError(f"{loser!r} is already merged into {done['name']!r}")
        name = winner_row["name"]
        if not _POINTER_RE.match(f"merged into [[{name}]]"):
            raise ValueError(f"{name!r} cannot be written as a merge pointer")

        path = note_path(self._data_dir, name)
        loser_path = note_path(self._data_dir, loser_row["name"])
        if loser_path.exists():
            text = loser_path.read_bytes().decode("utf-8", errors="replace")
            if (pointed := merged_into(text)) is not None:
                there = self._store.entity_winner(pointed)
                if there is None or int(there["id"]) != int(winner_row["id"]):
                    raise ValueError(f"{loser!r}'s note already says merged into {pointed!r}")
        if not _same_note(loser_path, path):
            await asyncio.to_thread(
                _merge_blocking,
                loser_path,
                path,
                render_header(loser_row["name"], loser_row["kind"]),
                render_header(name, winner_row["kind"]),
                loser_row["name"],
                name,
            )
        self._store.merge_entities(int(loser_row["id"]), int(winner_row["id"]), now=now)
        if path.exists():  # two note-less stubs leave the winner without one
            text = path.read_bytes().decode("utf-8", errors="replace")
            self._store.set_mention_count(int(winner_row["id"]), max(1, len(sections_in(text))))

    def _resolve(self, name: str) -> str:
        row = self._store.entity_winner(name)
        return name if row is None else row["name"]

    def graph(self, limit: int = 500) -> list[tuple[str, int, list[str]]]:
        """`(name, mentions, linked names)`, most mentioned first. What `daemon
        doctor` prints and what makes the M2 gate checkable by reading it."""
        out = []
        for row in self._store.entities(limit):
            linked = [other["name"] for other in self._store.links_for(int(row["id"]))]
            out.append((row["name"], int(row["mention_count"]), linked))
        return out


def _append_blocking(path: Path, header: str, section: str) -> None:
    secure_dir(path.parent)
    with open_private_append(path) as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        prefix = header if header and path.stat().st_size == 0 else ""
        handle.write(f"{prefix}\n{section}")
        # The note is the source of truth and the mirror fsyncs on every commit,
        # so skipping this would make the original less durable than its index.
        handle.flush()
        os.fsync(handle.fileno())


def _merge_blocking(
    loser_path: Path,
    winner_path: Path,
    loser_header: str,
    winner_header: str,
    loser: str,
    winner: str,
) -> None:
    secure_dir(loser_path.parent)
    with open_private_append(loser_path) as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        text = loser_path.read_bytes().decode("utf-8", errors="replace")
        if merged_into(text) is not None:
            return  # copied and pointed already; only the mirror was behind
        if not text:
            # A linked-only stub has no note. It gets one, because the pointer
            # has to live in a file for `rebuild` to find.
            handle.write(loser_header)
            handle.flush()  # before the pointer, which bypasses this buffer
        # Everything but the H1: hand-written prose above the first section is
        # as much the loser's as the sections are.
        content = text.removeprefix(f"# {loser}\n").strip()
        if content:
            block = f"## merged from {loser}\n{content}\n"
            existing = (
                winner_path.read_bytes().decode("utf-8", errors="replace")
                if winner_path.exists()
                else ""
            )
            # Already there when a previous attempt stopped before the pointer.
            if block not in existing:
                _append_blocking(winner_path, winner_header, block)
        _write_pointer(handle.fileno(), winner)


def _write_pointer(descriptor: int, winner: str) -> None:
    os.write(descriptor, f"\nmerged into [[{winner}]]\n".encode())
    os.fsync(descriptor)


# --- rebuild ----------------------------------------------------------------


def rebuild(data_dir: Path, store: Store) -> int:
    """Restore `entities` and `entity_links` from the notes. Returns entities seen.

    Idempotent in the sense that matters: `mention_count` is recomputed from the
    number of dated sections rather than incremented, so running this twice does
    not double it. That is also the only reconstruction available - the count is
    not written in the file, it is implied by how many times the file was written.

    A note carrying a merge pointer is restored as a merged row, never as a live
    entity, and its own links are not redrawn: its text was copied into the
    winner's note, which draws them. Pointers are applied after every file has
    been read, since either end of one may sort first.

    A file two spellings share is restored under its stem - the spelling that
    created it - unless the database still knows which of them won.
    """
    directory = entities_dir(data_dir)
    if not directory.exists():
        return 0

    seen = 0
    links: list[tuple[int, str]] = []
    pointers: list[tuple[int, str]] = []
    restored: list[tuple[Path, int]] = []
    for path in sorted(directory.glob("*.md")):
        text = path.read_bytes().decode("utf-8", errors="replace")
        try:
            name = safe_name(path.stem)
        except UnsafeName as exc:
            logger.warning("entities: skipping note (%s)", exc)
            continue
        mentions = max(1, len(sections_in(text)))
        relative = path.relative_to(data_dir).as_posix()
        entity_id = store.upsert_entity(name=name, kind=None, file=relative, now=clock_now())
        winner = store.entity_winner(name)
        if merged_into(text) is None and _same_note(path, note_path(data_dir, winner["name"])):
            entity_id = int(winner["id"])
        store.set_mention_count(entity_id, mentions)
        restored.append((path, entity_id))
        seen += 1

        if (target := merged_into(text)) is not None:
            pointers.append((entity_id, target))
        else:
            links.extend((entity_id, other) for other in links_in(text))

    def row_for(name: str) -> int | None:
        """The id `name` stands for, creating the stub a note without a file has."""
        try:
            safe = safe_name(name)
        except UnsafeName:
            return None
        if (row := store.entity_winner(safe)) is not None:
            return int(row["id"])
        # Another spelling of a file already read is that file's entity.
        path = note_path(data_dir, safe)
        for other_path, other_id in restored:
            if path.exists() and os.path.samefile(path, other_path):
                return other_id
        return store.upsert_entity(
            name=safe,
            kind=None,
            file=(ENTITIES_SUBDIR / f"{safe}.md").as_posix(),
            now=clock_now(),
        )

    for loser_id, target in pointers:
        winner_id = row_for(target)
        if winner_id is None:
            continue
        try:
            store.merge_entities(loser_id, winner_id, now=clock_now())
        except ValueError as exc:  # a loop, which only hand editing can make
            logger.warning("entities: skipping merge pointer (%s)", exc)

    for entity_id, other in links:
        if (other_id := row_for(other)) is not None:
            store.link_entities(entity_id, other_id)
    return seen
