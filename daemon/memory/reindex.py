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
"""

from __future__ import annotations

import logging
from pathlib import Path

from daemon.memory import log
from daemon.memory.base import LoggedMessage
from daemon.memory.quality import SIDECAR_PATH, QualitySidecar
from daemon.memory.store import Store

logger = logging.getLogger(__name__)

REBUILT_CHANNEL = "unknown"
"""Rebuilt rows cannot say which channel they arrived on."""


def reindex(data_dir: Path, store: Store) -> int:
    """Insert every markdown record the mirror is missing. Returns the count."""
    log_dir = data_dir / log.LOG_SUBDIR
    if not log_dir.exists():
        return 0

    inserted = 0
    files: list[str] = []
    for path in sorted(log_dir.glob("*.md")):
        records = log.read(path)
        if not records:
            continue
        relative = path.relative_to(data_dir).as_posix()
        files.append(relative)
        mirrored = store.count_for_log_file(relative)
        for record in records[mirrored:]:
            store.insert_message(
                LoggedMessage(
                    ts=record.ts,
                    role=record.role,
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
    _reapply_labels(data_dir, store, files)
    return inserted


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
