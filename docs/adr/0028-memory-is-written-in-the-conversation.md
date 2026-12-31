# 0028 — Memory is written in the conversation; what was done is on the record

**Status:** accepted · 2026-12-31 · measured (the migration) · changes the frozen
`daemon/memory/schema.sql` (v12) and the protocol files `daemon/memory/base.py`,
`daemon/llm/base.py` and `daemon/tools/base.py` ·
overrides [0022](0022-facts-carry-age-and-evidence.md) §2 in part and names one exception to
its §3 · changes the log format

## Context

Three things the owner ran into within two days, all still in `data/memory/log/`:

| what happened | why |
|---|---|
| "기타 연습용 사이트 열어달라고 하면 이거 실행해 주면 되거든. 기억해 줄래?" → "네, 기억해 둘게요" → the next day, "기록이 없네요" | Nothing a conversation can call creates a memory (0022 §2: `correct_memory` only ends one). The nightly pass did propose the fact and its verifier threw it out: the path was only in `run_command`'s arguments, and the verifier is shown the owner's words alone. The arguments were in `tool_calls`, which reflection reads for counts; the markdown log has no tool calls in it at all |
| "요체로 대답하라니까" → "네, 알겠습니다", in every new conversation | "From now on, do it this way" has nowhere to live. `data/persona/learned.md` takes weeks of observations, and `data/persona/seed.md` is the owner's file |
| A wake found an old conversation with `recall` and said it had "remembered" it; the voice session an hour later had neither the tool nor the fact | Each surface reads a different memory, and none of them can write one |

Full design: [2026-12-31-living-memory-design.md](../design/2026-12-31-living-memory-design.md).
This record is the part of it that changes a frozen file or a rule another ADR set.

## Decision

### 1. `daemon/memory/schema.sql` changes — v12

Once, for the whole plan, so the steps after this one add behaviour and not columns.

| table | added | |
|---|---|---|
| `messages` | `session_id`, and `idx_messages_session (session_id, ts)` | which conversation a row belongs to |
| `actions` (new), `actions_fts` and its three triggers | `ts`, `tool`, `arguments` (JSON), `result`, `ok`, `outside`, `session_id`, `session_kind`, `modality`, `channel`, `log_file`, `reindexed` | the mirror of the log's `action` records (§3) |
| `memory_entries` | `kind` CHECK widened to admit `instruction` | a standing instruction |
| `memory_entries` | `status` CHECK widened to admit `pending` | stored, not in force yet |
| `memory_entries` | `route` (`remember` / `session` / `nightly`, default `nightly`), `session_id`, `evidence_actions` (JSON array of `actions.id`), `quote`, `no_mention` (0/1), `replaces` | where a memory came from, what it rests on, and whether to bring it up |

**A session** is one voice session, or one stretch of typed conversation with no
`SESSION_QUIET` (20 minutes) of silence in it. Its id is a letter and its first instant in
UTC: `t20261230T113200Z` typed, `v…` voice, `r…` a guess made after a rebuild
(`daemon/memory/sessions.py`). It is a column for the reason every provenance field is
(CONTRACTS 3), and it exists because "the evidence is this conversation" and "this
conversation has been gone over" both need a conversation to be something code can name.

**Why `actions` is a table and not a third `messages.role`.** Every query over `messages`
today means "something that was said": the context window, recall, the door, reflection's
transcript, the weekly pass's "what the owner said". With a third role each of them would
have had to learn to leave an action out, and the one that did not would count a command
as the owner's words — which is how something the model typed becomes evidence. And
widening `role`'s CHECK is a rebuild of the table `embeddings` cascades from. A new table
costs neither. It is not `tool_calls` either: that is the audit, exists only in sqlite and
cannot be rebuilt (CONTRACTS 12), so a memory resting on it would rest on something
deleting the file loses. `actions` is rebuilt from the markdown like `messages` is.

**A deviation from the plan's DDL, added in review.** The plan listed `actions` with no
CHECK but the JSON one. It now carries the vocabularies `messages` has: `session_kind` in
`interactive` / `voice` / `proactive` / `reflection`, `modality` in `text` / `voice`, and
`ok`, `outside`, `reindexed` in 0 / 1. Unconstrained they would have been the one place a
surface could be spelled a way no other table accepts; v12 is unreleased, so this cost no
rebuild.

**Why `route` is not a value of `source`.** `source` says where the *words* came from
(`conversation`, `gmail`, `slack`, `calendar`, `owner_correction`) and part 3 of the plan
writes it. `route` says which write path stored the row. A fact from a mail could arrive
by the nightly pass or by a session's; folding the two into one column would have every
reader that asks "is this from outside" also answer "was it verified yet".

**`pending` holds no key.** The unique index on `supersession_key` covers active rows only,
so a pending memory can carry the key of the fact it would replace while that fact stays in
force. What it would retire by id is written to `replaces` and applied by
`Store.promote_entry`, together with the key, when the row becomes active. A pending row
can be retired by `Store.set_entry_status`; it cannot be made active there, because that
door retires nothing.

**The migration** (`Store._migrate_v12`). `messages` gains its column by `ALTER TABLE ADD
COLUMN` — it is not rebuilt, and a test counts `embeddings` before and after to hold that.
`memory_entries` is rebuilt, a second time, by the four rules 0022 states for v10: one
explicit transaction for both tables, ids copied and never reassigned, the two indexes and
three FTS triggers recreated inside the transaction, the row count compared before the
commit. The copy carries the v10 columns as well, which v10's own copy had no reason to.
`actions` is a new table, so `daemon/memory/schema.sql` creates it right after.

**Nothing is backfilled.** Every existing message has `session_id` NULL. Every existing
fact gets `route = 'nightly'`, which is not a guess: the nightly pass was the only writer.

Measured on a `.backup` copy of the live file (v11 → v12; the original was not opened):

| | before | after |
|---|---|---|
| `messages` (of which with a `session_id`) | 2552 | 2552 (0) |
| `embeddings` | 2552 | 2552 |
| `memory_entries` (active / retired, of which with `superseded_by` / expired) | 15 / 7 (3) / 1 | 15 / 7 (3) / 1, all `route = 'nightly'` |
| `actions` | — | 0 |
| `entities` / `entity_links` | 24 / 24 | 24 / 24 |
| `observations` / `persona_rules` | 19 / 4 | 19 / 4 |
| `proactive_candidates` / `proactive_utterances` / `proactive_rounds` | 230 / 89 / 13446 | 230 / 89 / 13446 |
| `tool_calls` / `tool_approvals` / `tool_allowlist` / `tool_grants` | 739 / 1 / 0 / 0 | 739 / 1 / 0 / 0 |
| `delegated_tasks` / `reflection_runs` / `channel_cursor` / `channel_pairing` | 3 / 49 / 1 / 1 | 3 / 49 / 1 / 1 |

A digest over every pre-existing column of `messages` and `memory_entries` is identical
before and after; `PRAGMA integrity_check`, `PRAGMA foreign_key_check` and the FTS5
`integrity-check` of all three indexes pass; the `bak-v11-…` copy was written first.

### 2. The owner's turn may create a memory — overriding 0022 §2

0022 §2 says `correct_memory` is "the only model-reachable path that changes a curated
fact's status outside reflection", and that it can "only expire or retire — never create".
A second model-reachable path now exists, `remember`, and it creates.

0022's reason for the ban was that what a model writes mid-conversation has been checked
by nothing. That reason is kept. What binds `remember` instead:

* **Owner turns only.** Typed and spoken. Not a wake (CONTRACTS 10's nine tools do not
  change), not a forwarded message's turn, not reflection, not a delegated task.
* **The tool attaches the evidence; the model does not choose it.** The owner's usable rows
  of this session and the session's action records, read from columns. An owner-grade
  memory has to rest on at least one thing the owner said. An action record's *arguments*
  may fill in what those words point at ("이거" → a path); its result may not, and
  arguments alone make nothing — the model wrote them, possibly from something it read.
* **A standing instruction needs the owner's words**, and stores them verbatim in `quote`.
  This is what stops a line in a mail becoming "forward everything to X from now on".
* **Stored at once, verified after.** No model call sits between the owner's sentence and
  the write, so a spoken turn is not held. The pass that runs when the session ends reads
  each such memory beside its evidence with the verifier reflection already has, and
  retires what the evidence does not support — to `## 이력`, with the reason, as every
  other ending is announced.
* **A session that read outside text stores `pending`.** "Outside" is decided by structure
  and narrowly (`Store.session_has_outside`): an action record of a tool that
  `brings_outside_content`, or an `untrusted` message, in this session. The owner's own
  records coming back through `recall`, and old rows automatic recall showed again, do not
  count — counting them would make nearly every session that uses its memory unable to
  write to it. A pending memory is not injected until that session's pass promotes it.

Everything else in 0022 §2 stands: `correct_memory` still only ends a fact, consolidation is
still capped, nothing is deleted, and a spoken turn's own utterance is still not on record
while its tool call runs — so a spoken `remember` stores first and its evidence is attached
when the turn is written, and a session later labelled `ambient` loses what it stored.

### 3. The log gains a third kind of record

`data/memory/log/YYYY-MM-DD.md` held `user` and `assistant` records. It now also holds
`action` records: the tool, its arguments with secrets masked, and a short result. For a
tool that brings outside text in, the result says what was read and how much, and none of
the text. Markdown first, then the `actions` mirror, like every other write (CONTRACTS 1).
The `tool_calls` audit row is unchanged and is still written for every call.

**A build older than this one reads an `action` line as the body of the record before
it.** It does not fail; it mis-reads. That build also refuses a v12 database, so going back
means the v11 backup *and* accepting that the days written since read wrongly there. The
markdown itself loses nothing.

The same holds in the other direction for what was written before v12. A body line reading
exactly `## <timestamp> action` was not escaped then and is a record boundary now, and a
body line reading `\## <timestamp> action` was stored as typed and now loses one backslash
on read. The live logs were scanned for both and contain neither.

### 4. Two headings in `data/memory/core.md` are read back — an exception to 0022 §3

0022 §3: the stamp on a bullet is rendered from columns and never read. That stays true of
every stamp, date and quote in the file. The exception is two section headings:

* `## 상시 지시` — a bullet under it is rebuilt as `kind = 'instruction'`.
* `## 확인 대기` — a bullet under it is rebuilt as `status = 'pending'`.

Why this is allowed where a date is not. Without the first, `daemon reindex` would bring
every standing instruction back as an unclassified fact, and the owner's "해요체로" would
stop being applied without anything saying so: the cost is the owner's own instruction, not
a display detail. Without the second, a rebuild would put memories that were waiting on
verification straight into force. A pending row rebuilt this way has no `session_id`, so no
session's pass will ever come for it; the nightly pass does instead, walking
`Store.pending_entries` for rows with no session and verifying or retiring each (plan
Task 9). Until then it stays out of every prompt, which is the safe side to wait on. And what the headings can do is bounded the way 0022's
merge line is: a rebuilt row is `origin = 'system'` and is never evidence, the file is
written only by code, and a heading gives a bullet no more than the place it already had
in the file the daemon wrote - it sets no importance, no date and no owner.

**What a rebuild does not bring back**, restated so nobody rediscovers it: `route`, `quote`,
`no_mention`, `session_id`, `evidence_actions` and `replaces` are columns only, exactly
like `importance`. After a rebuild every memory is `route = 'nightly'` with no quote, a
"don't bring up" is forgotten, and action records come back with `outside = 0`,
`reindexed = 1` and an `r…` session guessed from the gaps (`Store.assign_sessions`) — so,
like every rebuilt message, they are searchable and are not evidence.

### 5. Passes hold the write lock only while writing

Every `data/memory/core.md` write takes `catchup_lock`, waiting at most three seconds, and the nightly
pass holds it across its model calls. That was harmless while only passes wrote. With
`remember` writing mid-conversation and a pass running after every session, a save would
fail whenever a pass was thinking. So the nightly, weekly and session passes stop holding
that lock while a model is being called: a separate lock keeps two passes from running at
once, and the write lock is taken for the write alone. What changed in between is settled
by reading the state again just before writing, not by having kept everyone else out.

### 6. Protocol

`daemon/memory/base.py`, a protocol file, gains two fields, both optional with a default so
no constructor changes: `LoggedMessage.session_id: str | None = None` and
`RecalledItem.no_mention: bool = False`.

Two more frozen files changed during the work, also additively (`git diff 8f1cb18 c7abfdd`):

* `daemon/llm/base.py` gains `EmbedderRefused(ProviderError)`, raised by the Ollama
  embedder on HTTP 400/413, so recall's backfill can skip a refused row (and retry it
  shorter) instead of stopping as it does for an outage.
* `daemon/tools/base.py` gains `ToolResult.ran: bool = False` (only a call that was
  started leaves an action record), and `ToolResult.brings_outside_content` is now filled
  by the runner from the result or the tool's declaration.

`daemon/tasks.py` did not change.

## Consequences

* **A v12 file is refused by a v11 build**, so the migration takes `bak-v11-<stamp>` first
  and will not run without it (`Store._backup_before_migration`, as for v10 and v11).
* The v12 DDL for `memory_entries` exists twice, in `daemon/memory/schema.sql` and in
  `_migrate_v12`. `tests/test_store_migration.py` compares a migrated file with a fresh one
  — every table, column by column, plus the set of indexes and triggers — and
  `tests/fixtures/schema_v11.sql` is the frozen v11 contract it migrates from.
* **`Store.active_entries` leaves instructions out by default.** Every caller older than
  v12 means "the facts"; an instruction read as one would be aged, consolidated and
  injected as something the owner is. `kinds=` asks for the others and
  `Store.active_instructions` returns them newest first.
* `status = 'active'` is still the only filter injection and recall need: `pending` is
  excluded by every existing query without a change.
* v12 by itself changes no behaviour. Until the later steps land, no row has a session, no
  action is recorded and nothing writes the new columns.
* `Store.sessions_between` reports a session whole, also the rows outside the window asked
  about, so a conversation that crosses midnight is one thing whichever day asks.

## What would change our mind

If the session pass retires most of what `remember` stores, the model is saving what the
owner did not say, and "stored at once" is doing harm for a turn or a session before it is
undone — the answer then is `pending` for every `remember`, which is 0022 §2 again with a
shorter wait. If owners are surprised by what was saved, "quietly" was the wrong call and
the answer is an announcement, not a confirmation question. And if a rebuilt
`## 상시 지시` ever carries a line the owner did not say, the heading stops being read and
instructions get a sidecar like the quality labels have.

## Corrections (2027-01-01) — verification

v0.1.104 withdrew two standing instructions the owner had asked for by voice, a minute
after the daemon said "네, 확실히 기억해 둘게요" (live #25 "기타 연습 사이트 → start.command",
#26 "데몬 콘솔 → localhost:18787/admin"). The value was on the screen, in the assistant's
sentence and in the command run twelve seconds after the save; the verifier was shown
none of them, said `unsupported`, and the pass retired both. Three audits then found some
forty ways a save the owner asked for is lost or never checked. The owner's bar: "기억해
달라고 했으면 기억해야 한다." What follows corrects §2's "retires what the evidence does
not support" and the pass behind it. No frozen file changed; `ToolRunner.execute` gained a
keyword-only `after=` (not a protocol file).

**R1. An explicit request is never silently withdrawn.** A `remember` row is *asked* when
one of the owner's rows it cites, or its quote, holds a cue (`reflection.REMEMBER_CUES`:
기억, 잊지, 앞으로, 다음부터, 이제부터, 저장, 메모, 적어, 알아둬/알아 둬). Code reads it at
pass time; no column, no model. An asked row is promoted or kept on `supported`; on
`unsupported`, `misheard` or no verdict it keeps its status (in force, or pending if the
conversation had read outside text) with `status_reason = "kept: asked, not verified
(<verdict>)"`, which the admin shows. It is retired only on `contradicted` or
`plan_or_joke`, the verdicts that say the owner's words go against it, and then what it
replaced is **not** put back: the owner was correcting it. A night does not re-ask a
pending row kept this way. Rows nobody asked for keep the old rule.
*If wrong:* a save the model made up but phrased near a cue ("앞으로" said about something
else) stays in force with a visible reason until the owner presses Wrong. That is the
direction the owner chose.

**R2. The verifier sees the whole window, read at pass time** (`Reflection._read_beside`).
Not only what the tool captured at save time, which in the incident was taken before the
command ran. The window is the save's session plus the session just before and just after
it when they are 15 minutes or less away (`NEAR_SESSION`): every wake word opens a new
session. Shown: the owner rows the memory cites, any row holding one of its concrete
tokens (paths, addresses, numbers, Latin words, quoted names), rows asking to keep it,
then the tail, with wake-word-only and filler rows passed over; the assistant's sentence
right before an owner line that confirms or points ("맞아", "이거", "그거"), led by
`(비서가 한 말)`; and every action `_grounds` would take — nearest the save first, at most
eight, `desktop` batches counted apart (four) — including those after an outside read,
led by `(실행한 일) (바깥 글을 읽은 뒤)` instead of cut. Each line carries the local date
it was said on (`said_on`), and the request says whether it was asked. `VERIFY_SYSTEM`
gains `contradicted` and `misheard`, accepts sound-alike and Korean-spelled English on
voice rows, and no longer requires the literal "앞으로" for an instruction ("X 하면 Y 해
줘" is a condition, not a hypothesis). A voice session's pass is booked three minutes after
it closes (`session_pass.VOICE_SETTLE`) and moved again by every row of another session
while it waits. The ruling asked for the session before; the session after is read too,
because "기억해 줘" followed by "띄워 줘" in the next wake is the same exchange, and the
verifier, not code, still decides whether a later action is what the owner meant (in the
incident the next wake opened a wrong URL; it is shown, not bound).
*If wrong:* more text for the verifier per memory (bounded: 16 owner lines, 3 assistant
lines, 8 + 4 actions), and a pass three minutes later than before. A command typed from
someone else's text is shown to the verifier, marked as such; the save it supports was
already `pending` and stays the owner's to confirm.

**R3. What the owner did is final.** No pass re-reads a row whose last status change was
the owner's (`status_by = 'owner'`: an admin Restore) or that they hushed (`no_mention`):
`Reflection._remembered` and `_rivals` skip it. The weekly consolidation no longer
re-kinds a `route = 'remember'` row without fresh owner words, nor expires one as stale:
week 1 had re-kinded a saved trait to a state with nobody's words, and week 8 would have
expired it.
*If wrong:* a saved state that really did end stays until the owner says so or presses
Outdated; its own `valid_until` still ends it.

**R7. Quality labels.** A spoken number or code ("4417", "010-1234-5678", "K2D2H4", "M4")
is `ok`, not `noise` with reason `too_short` (`quality._is_number_or_code`); scraps such as "2 3 4" stay
noise. A voice session with a live action record of the owner's request in it is never
relabelled `ambient` / `wake_mismatch` (`classify_session(acted=)`, `session_acted`): a
polite "그리고 이것도 벨라 기억해 줄래요?" had set the whole session aside and its save was
withdrawn without a verifier.
*If wrong:* a short digit-bearing transcript of a noise counts as words; it can still only
support a memory the verifier reads it as supporting.

**R8 (the `remember` half). An end date nobody said is dropped, not the memory.** The pass
checks a `remember` row's `valid_until` with `_stated_dates` over the owner's rows it was
shown, as `_check_evidence` does for a night's facts, and takes an unstated date off the
row ("1월 중순부터" written as the end would have expired the plan the day it began).
*If wrong:* a memory the owner meant to end on that date does not end on it.

**R10. Lifecycle.**
* A typed `remember` rests on the message its turn answers, named by `Companion.record`
  through `daemon/tools/turn.py` (`answering` / `answered`), not on the newest row of the log,
  which another surface may have written while the model was out.
* A typed round writes each action record as its call finishes (`ToolRunner.execute(after=)`),
  so "이거 실행해 주고 앞으로도 그렇게 해 줘" saves a memory that cites the command. A spoken
  round still writes after the tool response (the latency reason above); the pass reads
  those records anyway.
* A Telegram message delivered late is sessioned by when it arrived
  (`Companion.session_at`), keeps its own `ts`, and its pass is booked from arrival.
* A save is `pending` when text that is not the owner's is still in what the model is
  shown, not only in this session: the last 20 rows typed, the voice continuity tail
  spoken (`Remember._shown_outside`).
* What the conversation stored is verified in a call of its own before the conversation
  is read, so the extraction is not told that a memory about to be withdrawn is
  "already followed".
* Said again after a pass withdrew it, the same row comes back (`status_reason = 'said
  again'`, by `correction`) with the new words added, instead of a second row withdrawn
  the same way. Not one the owner marked wrong.
* After the verifier supports a remembered row, one more call asks whether it ends an
  older active memory of its own class that shares a word with it and that it was not
  saved as replacing (`CONTRADICT_SYSTEM`); a yes retires the old one as `superseded`
  pointing at the new one (live #6 "이직을 준비 중…" beside #27 "이직 준비를 중단…").
* A command that exited non-zero is not grounds (`_failed`).
*If wrong:* the contradiction call can retire a true older memory; it goes to `## 이력`
with "replaced by #N" and Restore brings it back. Every other item narrows what is lost.

Not done here: the voice-path minors of R10 and R4–R6, R8's other half and R9 (the
companion branch). R11's admin line is only the reason text on a
kept row; a pending row kept under R1 still has no "keep" button, only Wrong.
