"""Rebuild the sqlite mirror from the markdown.

docs/CONTRACTS.md non-negotiable 1 says deleting the database must never lose
user data. Until this module existed that was an aspiration: nothing read the
markdown back, so a mirror write that failed after the markdown succeeded left a
turn that the model would never see again, with no way to notice and no way to
repair. Now the claim is executable.

Two situations, one mechanism:

  * A mirror write failed, or the process died between the two writes. The
    markdown has more records for a day than the mirror has rows.
  * The database was thrown away entirely. Every day is short by everything.

The log is append-only and ordered, so "short by" always means a missing tail:
compare counts per file and insert the records past the ones already there. That
is idempotent without needing a uniqueness key over the content - which would be
wrong anyway, since the same message legitimately repeats ("ㅇㅇ" twice in one
second is not a duplicate).

What cannot be recovered: provenance. The markdown deliberately carries none of
it (it lives in columns so a model cannot forge it in prose), so rebuilt rows get
defaults and are flagged `reindexed = 1`. Reflection has to be able to tell an
inferred origin from an observed one.

What is recovered although the log does not hold it: the door's quality labels,
from their own sidecar. See `_reapply_labels`.

Since docs/adr/0027 a day's file holds two kinds of record that go to two tables:
`user` / `assistant` to `messages`, `action` to `actions`. Each kind is compared
with its own mirror count and gets its own missing tail. One count for the file
would be wrong in both directions - a missing action would be "repaired" by
inserting the last message a second time. A rebuilt action record is
`reindexed = 1` like a rebuilt message, with `outside = 0` and the default
surface: searchable, and not evidence. Last, everything rebuilt is given a guessed
session (`Store.assign_sessions`), because the markdown keeps none.
"""

from __future__ import annotations

import logging
from pathlib import Path

from daemon.memory import actions, log, sessions
from daemon.memory.base import LoggedMessage
from daemon.memory.quality import SIDECAR_PATH, QualitySidecar
from daemon.memory.store import Store

logger = logging.getLogger(__name__)

REBUILT_CHANNEL = "unknown"
"""Rebuilt rows cannot say which channel they arrived on."""


def reindex(data_dir: Path, store: Store) -> int:
    """Insert every markdown record the mirror is missing. Returns how many
    *messages* that was; restored action records are logged, not counted here,
    so the number keeps meaning what its callers print it as."""
    log_dir = data_dir / log.LOG_SUBDIR
    if not log_dir.exists():
        return 0

    inserted = 0
    restored_actions = 0
    files: list[str] = []
    for path in sorted(log_dir.glob("*.md")):
        records = log.read(path)
        if not records:
            continue
        relative = path.relative_to(data_dir).as_posix()
        files.append(relative)
        restored_actions += _reindex_actions(
            store, [record for record in records if record.role == actions.ROLE], relative
        )
        said = [record for record in records if record.role != actions.ROLE]
        mirrored = store.count_for_log_file(relative)
        for record in said[mirrored:]:
            store.insert_message(
                LoggedMessage(
                    ts=record.ts,
                    role="user" if record.role == "user" else "assistant",
                    content=record.content,
                    # Inferred, not observed: the user's own turns are the user's,
                    # and anything the assistant said came from the agent. Both
                    # are marked reindexed so nothing downstream mistakes these
                    # for facts recorded at the time.
                    origin="owner" if record.role == "user" else "agent",
                    session_kind="interactive",
                    modality="text",
                    channel=REBUILT_CHANNEL,
                ),
                log_file=relative,
                reindexed=True,
            )
            inserted += 1
    if inserted:
        logger.warning(
            "reindexed %d message(s) the mirror was missing; provenance for those "
            "rows is inferred, not observed",
            inserted,
        )
    if restored_actions:
        logger.warning(
            "reindexed %d action record(s) the mirror was missing; they are marked "
            "rebuilt and are not evidence",
            restored_actions,
        )
    _reapply_labels(data_dir, store, files)
    # After both kinds are in: a session is cut from the gaps in one timeline of
    # messages and action records together. Only rebuilt rows with no session are
    # touched, so a healthy mirror is left exactly as it was.
    store.assign_sessions(sessions.SESSION_QUIET)
    return inserted


def _reindex_actions(store: Store, records: list[log.LogRecord], relative: str) -> int:
    """Mirror the tail of one file's action records, returning how many landed.

    A record whose body cannot be read (`actions.parse_body`) is left out before
    the count is compared, not after: it never has a row, so counting it would
    make the file look one short on every run and re-insert the last readable
    record each time.

    `outside` is 0 and the surface is a default because the markdown carries
    neither (docs/adr/0027 section 4). That is the safe reading only together
    with `reindexed = 1`, which is what tells a reader not to rest anything on
    the row.
    """
    readable = []
    for record in records:
        parsed = actions.parse_body(record.content)
        if parsed is None:
            # The timestamp only, never the body - it may quote the owner.
            logger.warning(
                "reindex: skipping an action record that cannot be read (%s in %s)",
                log.utc_iso(record.ts),
                relative,
            )
            continue
        readable.append((record.ts, parsed))
    mirrored = store.count_actions_for_log_file(relative)
    for ts, (tool, arguments, ok, result) in readable[mirrored:]:
        store.insert_action(
            ts=ts,
            tool=tool,
            arguments=arguments,
            result=result,
            ok=ok,
            outside=False,
            session_id=None,
            session_kind="interactive",
            modality="text",
            channel=REBUILT_CHANNEL,
            log_file=relative,
            reindexed=True,
        )
    return len(readable[mirrored:])


def _reapply_labels(data_dir: Path, store: Store, files: list[str]) -> int:
    """Put the sidecar's quality labels back on the mirror. Returns how many rows
    were corrected.

    The one thing about a row that is neither in the log nor inferable from it
    and still comes back, because `memory/quality.jsonl` is written by code and
    written first (`daemon/memory/quality.py`). Without this a rebuild would
    quietly turn every overheard meeting back into evidence, and undo every flip
    the owner made by hand.

    Run over every row the sidecar names rather than only the ones just inserted,
    which also closes the crash window the write order leaves open: a label that
    reached the sidecar and never reached its row is finished here, on the next
    start. Rows are matched by `(log_file, ts, sha1(content))` - an id does not
    survive a rebuild. `quality_by` is restored with the label, so an owner's
    ruling comes back sticky.
    """
    labels = QualitySidecar(data_dir).load()
    if not labels:
        return 0
    labelled_files = {key.split("|", 1)[0] for key in labels}
    restored = 0
    for relative in files:
        if relative not in labelled_files:
            continue
        for row in store.messages_in_log_file(relative):
            wanted = labels.get(QualitySidecar.key(relative, row["ts"], row["content"]))
            if wanted is None:
                continue
            if (row["quality"], row["quality_reason"], row["quality_by"]) == wanted:
                continue
            quality, reason, by = wanted
            restored += store.set_message_quality(int(row["id"]), quality, reason, by=by)
    if restored:
        logger.info("restored %d quality label(s) from %s", restored, SIDECAR_PATH)
    return restored
