# 0022 — Facts carry their age and their evidence; a fact may leave without a successor

**Status:** accepted · 2026-12-29 · measured · changes the frozen `daemon/memory/schema.sql` (v10) ·
overrides [0010](0010-supersession-needs-an-id-not-a-name.md) in part ·
§2 partly superseded by [0028](0028-memory-is-written-in-the-conversation.md)

## Context

The owner stopped using the daemon because it "kept saying weird things". An audit
of the live data (2026-08 → 2026-12) put part of that on memory itself, in three
ways the v9 schema had no column to express:

| what | measured on the live store |
|---|---|
| time-bound facts injected as present tense | 7 of 18 active curated facts ("이직을 준비 중", a flight on 11-22 that has passed) |
| facts retired in five months | 3, of which supersession accounts for 2; none for age |
| voice "user" rows with no Hangul | 126 of 731 (17%) — the room, a video, another language |
| other people's meetings stored as the owner speaking | the 11-30 and 12-08 sessions |
| curated facts that can name the message they came from | 0 of 21 |

A fact had a body and an importance. It could not say when it was true, what kind
of thing it was, or which sentence it rested on — so nothing could age it, check
it, or withdraw it when its source turned out to be a meeting the microphone
overheard. And `messages.origin` records whose turn a row *claims* to be; a voice
row is stamped `owner` whatever was heard.

[0010](0010-supersession-needs-an-id-not-a-name.md) also closed the only door a
stale fact could leave by: retirement is "only ever a side effect of a successor
being written". That is the right rule for a nightly pass that sees one day. It
means "이직을 준비 중" stays injected for ever unless the owner happens to say a
sentence that replaces it, because *finishing* something rarely produces a
successor fact.

Full design: [2026-12-29-memory-foundation-design.md](../design/2026-12-29-memory-foundation-design.md).

## Decision

### 1. `daemon/memory/schema.sql` changes — v10

`daemon/memory/schema.sql` is frozen (CONTRACTS). This changes it, deliberately and
once, for the whole memory-foundation plan, so later steps add behaviour and not
columns.

| table | added | |
|---|---|---|
| `messages` | `quality` (`ok` / `ambient` / `noise`, default `ok`), `quality_reason`, `quality_by` (`classifier` / `owner`) | the door: is this row fit to be evidence |
| `memory_entries` | `kind` (`trait` / `state` / NULL), `observed_at`, `last_confirmed_at`, `valid_until` (a local date), `evidence` (JSON array of `messages.id`), `source` (`conversation` / `gmail` / `slack` / `calendar` / `owner_correction`), `status_reason`, `status_by` | age and provenance |
| `memory_entries` | `status` CHECK widened to `active` / `retired` / `expired` | aged out is not the same as replaced |
| `entities` | `merged_into`, `aliases` (JSON array) | a duplicate is merged, not deleted |

`event` is not a `kind`. Something that happened once belongs to the episodic log,
which recall searches; the curated tier is what gets injected into every turn.

**The migration** (`Store._migrate_v10`). `messages` and `entities` gain columns by
`ALTER TABLE ADD COLUMN`. Widening a CHECK is a table rebuild in SQLite, so
`memory_entries` is rebuilt the way [0021](0021-the-calendar-read-happens-before-the-gate.md)'s
v9 rebuilt `proactive_candidates`: create the new shape, copy, drop, rename. Four
things differ from that precedent, because this table is not regenerable —
`importance`, `supersession_key` and the retirement chain cannot be rebuilt from
`data/memory/core.md`:

* all three tables change inside **one** explicit transaction, so a failure leaves
  a v9 file and not a half-v10 one that still says v9;
* row ids are copied, never reassigned — `superseded_by` names an id, and
  `memory_fts` is an external-content index keyed by rowid that the rebuild does
  not touch;
* the two indexes and three FTS triggers that `DROP TABLE` takes with it are
  recreated inside the same transaction;
* the row count is compared before the commit and a difference rolls back.

**Nothing is backfilled.** Every existing message becomes `ok`, every existing fact
gets `kind` NULL, no dates and no evidence. Labelling the log and dating the facts
needs a classifier and a search for evidence; that is the cleanup command's job,
dry-run first, and not something a schema bump does unannounced on open.

Measured on a `.backup` copy of the live file (v9 → v10; the original was not
opened for writing):

| | before | after |
|---|---|---|
| `messages` | 2014 | 2014 |
| `memory_entries` (active / retired, of which with `superseded_by`) | 18 / 3 (2) | 18 / 3 (2) |
| `entities` / `entity_links` | 22 / 22 | 22 / 22 |
| `embeddings` | 2014 | 2014 |
| the 13 other data tables | unchanged | unchanged |

A digest over every pre-existing column of `messages`, `memory_entries` and
`entities` is identical before and after; `PRAGMA integrity_check`,
`PRAGMA foreign_key_check` and the FTS5 `integrity-check` of both indexes pass.

### 2. A fact may be retired or expired with no successor — overriding 0010

0010's ban stays for the **nightly reflection** call: it may ADD or UPDATE and
nothing else. Two new paths may move a fact out of `active` without writing a
replacement:

* **Consolidation** — a weekly call that sees the whole sheet, each fact with its
  kind, age and evidence, and may propose retire / expire / merge. Code applies it
  after the same evidence checks as a new fact: the column check (the cited row
  is the owner's, was shown, and for a confirmation or an ending is new this
  week), then the verification call reflection makes
  (`reflection.verify_claims`), which reads each proposal beside the words it
  cites. Only `supported` is applied. A removal is put to the verifier as the
  sentence the words would have to say - "다음은 사실이 아니다 …", "다음은 이제
  끝났다 …" - and a merge needs the words to say both facts. The first build had
  only the column check; a probe and a live run both had an unrelated message
  of the owner's confirm, re-kind and retire facts. `daemon memory review` makes
  the same call over the evidence it finds for each old fact.
* **`correct_memory`** — a builtin tool the model may call when the owner says a
  fact is wrong or over ("그거 이제 아니야"), so the correction holds within that
  conversation. **This is the only model-reachable path that changes a curated
  fact's status outside reflection**, and it is bounded: callable only in a turn
  whose user message is `origin='owner'` and `quality='ok'` (never from a
  proactive turn, reflection, tool output or an overheard row); it can only expire
  or retire — never create, edit or delete; the triggering message id is stored as
  the evidence.

  **What "the turn's user message" can mean depends on the transport, and the
  text above is exact only for typed turns.** The text loop writes the owner's
  message down before it calls the model, so while the tool runs that row exists:
  its label is checked and its id is the evidence. A spoken turn's transcript is
  written at the turn boundary, *after* its tool calls
  (`daemon/voice/gemini_live.py` accumulates and flushes), so during a spoken
  call the newest voice row is the previous utterance. The tool does not judge the
  owner by that row or cite it (`daemon/tools/memory_tool.py:_turn_row`): a spoken
  correction passes on the origin gate alone and records no evidence id, and an
  overheard session — labelled `ambient` only when it ends — cannot be refused
  while it is in progress. Accepted because every such change is announced and one
  click from undone; the `tool_calls` audit row still records the call and its
  `note`.

Expiry by date (`valid_until` in the past) is deterministic code, not a model
decision, and is not what this section is about.

0010's reason was that a memory system's worst failure is the one it does not
announce. That reason is kept; the mechanism that served it is replaced by three
others:

* **Announced.** Every such change writes `status_reason` and `status_by` on the
  row, moves the bullet to `## 이력` in `data/memory/core.md`, and appears in the run's
  artifact and the admin history with the model's evidence. A fact cannot leave
  without a line a human can read saying why.
* **Reversible.** Nothing is deleted — `retired` and `expired` are statuses on a
  row that stays. One admin action ("되살리기") puts it back.
* **Capped.** Consolidation applies at most **5** retirements-or-expiries per run.
  A run that has gone wrong cannot empty the sheet; it can cost five facts, each
  announced and each one click from back.

Two limits of that, stated rather than left to be found. Expiry for staleness,
the one ending that cites nothing, is open only to a `state` that some message
has dated: it must carry `observed_at` or `last_confirmed_at`. A fact with
neither - every fact the v10 migration carried over, and every fact a rebuild
restores - is "unconfirmed", is shown as such, and ends only on the owner's
words, whatever kind it is given later. (As first built that protection was a
one-week delay: a re-kind to `state` needs no evidence, and the week after it
the fact was a stale state like any other, counted from `created_at`.) An
owner's Restore restarts the 45 days from the day it was pressed, without
touching the dates shown, so the pass cannot take back the next week what the
owner put back. And a re-kind - of a fact or of an entity - has no admin undo;
it is announced in the run's artifact and nowhere else.

**Not built: `source='owner_correction'`.** The design (§6) has reflection
record what an owner's correction established as a fact of its own with that
source. Nothing writes `source` at all yet; every row carries the column's
default. The correction itself is not lost - it is on the row it ended
(`status_by`, `status_reason`, the evidence id) - so what is missing is the
successor fact's provenance, not the correction. Deferred, not dropped.

So a retired row may now have `superseded_by` NULL. That was already true once in
the live store (3 retired rows, 2 with a successor), which is to say the schema
never enforced 0010 — the reflection code did, and still does for its own call.

### 3. Kind and dates are columns only; the stamp in `data/memory/core.md` is display

`data/memory/core.md` gains a short human-readable stamp on each bullet (`— 상태, 9/2 확인`) and
a `## 이력` section. The stamp is **rendered from the columns and never read back**:
`rebuild` strips it. `kind`, `observed_at`, `last_confirmed_at`, `valid_until`,
`evidence`, `source`, `status_reason` and `status_by` live only in sqlite, exactly as
`importance` and `supersession_key` already do.

This keeps CONTRACTS non-negotiable 3 as written — prose never *sets* a control
field. A date a model or a hand-edit wrote into the markdown cannot expire a fact
or keep a dead one alive.

The cost is the one `importance` already pays, restated so nobody rediscovers it:
after `daemon reindex` from the markdown alone, every fact comes back with `kind`
NULL (treated and rendered as an unconfirmed `state`), no dates and no evidence.
History bullets come back as `retired` rows, so `## 이력` survives. Quality labels
are a different case — an owner's flip is something the owner did — and are kept
in a sidecar the rebuild reads; that is the door's design, not this record's.

Entity kinds are the same: `entities.kind` lives only in sqlite, so a rebuild from
the notes loses `place` and every other re-kind. That is why proactive eligibility
for the owner and the assistant is also derived in code from their configured names,
not from the stored kind alone. **One explicit exception to "never read back":** an
entity merge is recorded as a `merged into [[winner]]` line in the loser's note, and
`rebuild` reads it. It is acceptable because it promotes and weights nothing — it
only folds two notes together, both of which stay on disk — and only the merge code
can write it, since the same words in model text are quoted.

## Consequences

* A v10 file is refused by a v9 build (`Store.apply_schema` raises rather than
  write into a shape it does not understand). Rolling the daemon back after it has
  started once on v10 therefore needs the pre-upgrade database, so **the migration
  takes that backup itself, and will not run without it**: before the first
  statement, `Store._backup_before_migration` writes
  `daemon.sqlite3.bak-v9-<YYYYmmdd-HHMMSS>` beside the database, mode 0600, through
  sqlite's online backup rather than a file copy (the file is in WAL mode, and a
  copy of the main file alone silently drops whatever is still in `-wal`). If the
  backup cannot be written the migration raises and nothing is changed — refusing
  to start costs a restart, migrating without a way back could cost the facts. The
  way back is to stop the daemon and put that file back as `daemon.sqlite3`. The
  backup is logged, never pruned, and holds everything the main file does.
* The v10 DDL for `memory_entries` exists twice, in `daemon/memory/schema.sql` and in
  `_migrate_v10`. `tests/test_store_migration.py` compares a migrated file with a
  fresh one column by column, order included, so the two cannot drift silently.
  `tests/fixtures/schema_v9.sql` is a frozen copy of the v9 contract for that test.
* `status = 'active'` remains the only filter injection and recall need: `expired`
  is excluded by every existing query without a change.
* Until the later steps of the plan land, the new columns hold only defaults and
  nothing reads them. v10 by itself changes no behaviour.
* **Protocol.** `RecalledItem` (`daemon/memory/base.py`, a protocol file) gained
  `entry_id`, `kind` and `last_confirmed_at`, all optional and defaulting to
  `None`, so that injection can show a fact's id and age (plan Tasks 4 and 7).

## What would change our mind

If the consolidation cap is hit on most runs, the pass is proposing more than the
owner can review from a history page, and "announced" has become "logged" — the
answer then is approval before applying, which is 0010's position again by another
route. And if "되살리기" is used on more than the odd fact, the pass is wrong often
enough that reversibility is doing the work accuracy should; retire-without-
successor goes back behind a human.

For the columns-only rule: if owners turn out to want to fix a date by editing
`data/memory/core.md`, the answer is an admin action that writes the column, not a parser that
trusts the file.
