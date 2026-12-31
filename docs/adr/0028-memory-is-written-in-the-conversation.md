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
like every rebuilt message, they are searchable and are not evidence. *(Corrected
2027-01-01: `valid_until`, `no_mention` and an owner's restore now come back, from three
marks in the stamp - see Corrections, R9.)*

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
  `Store.active_instructions` returns them newest first - by when the owner said them,
  since the corrections of 2027-01-01 (R4), not by `updated_at`.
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
the sentence it was bound to - its quote, which is the typed turn's message or the spoken
utterance bound after the call, and only while a row it cites with those words is still
usable owner words - is a request to keep (`Reflection._asked`). Never the other rows it
cites: a spoken save cites the conversation's last few lines, and "이것도 좀 기억해줄래?",
#26's request, sat among the rows of #27 and #28. Request forms only
(`daemon.memory.standing.asks_to_remember`, the one definition, also what binds a call to
an instruction under R6): 기억해 줘/둬/놔, 잊지 마, 저장해, 메모해, 적어 둬, 알아 둬, and
앞으로/다음부터/이제부터 followed by a request. Not a quiz ("강아지 이름 기억해?", 기억나,
기억하지, 기억함) and not a word holding the letters (적어도, 메모리, 메모장, 저장소, "앞으로 가
봐"). Code reads it at pass time; no column, no model. An asked row is promoted or kept on
`supported`; on `unsupported` or `misheard` it keeps its status (in force, or pending if
the conversation had read outside text) with `status_reason = "kept: asked, not verified
(<verdict>)"`, which the admin shows. With no verdict at all (the model failed or left it
out) the row is not touched and the session stays unmarked, so the next pass reads it
again. It is retired only on `contradicted` or `plan_or_joke`, the verdicts that say the
owner's words go against it, and then what it replaced is **not** put back: the owner was
correcting it. A night does not re-ask a pending row kept this way. Rows nobody asked for
keep the old rule.
*If wrong:* a save the model made up on a turn whose words ask to keep something else
stays in force with a visible reason until the owner presses Wrong. That is the direction
the owner chose. A request phrased outside the list is read as not asked, and is withdrawn
on `unsupported` as before. ("이거 꼭 챙겨 둬", the example here at first, is on the list
since Task B's review round 1.)

**R2. The verifier sees the whole window, read at pass time** (`Reflection._read_beside`).
Not only what the tool captured at save time, which in the incident was taken before the
command ran. The window is the save's session plus the session just before and just after
it when they are 15 minutes or less away (`NEAR_SESSION`): every wake word opens a new
session. Shown: the owner rows the memory cites, any row holding one of its concrete
tokens (paths, addresses, numbers, Latin words, quoted names), rows asking to keep it,
then the tail. A line of only the wake word and a sound (음, 어, 잠깐, 그리고, 네, 응) gives
way, and only when the rows do not all fit (`reflection.fill_window`); "이름은 초코" is a
whole answer and is never passed over. The assistant's sentence right before an owner line
that confirms or points ("맞아", "이거", "그거"), led by `(비서가 한 말)`, unless it was
written at or after the first outside text in the window: that one may be the page in the
assistant's words (the rule `MemoryRecall.lookup` keeps for the daemon's lines) and is not
shown at all. And every action `_grounds` would take — nearest the save first, at most
eight, `desktop` batches counted apart (four) — including those after an outside read,
led by `(실행한 일) (바깥 글을 읽은 뒤)` instead of cut. Each line carries the local date
it was said on (`said_on`), and the request says whether it was asked. `VERIFY_SYSTEM`
gains `contradicted` and `misheard`, accepts sound-alike and Korean-spelled English on
voice rows, and no longer requires the literal "앞으로" for an instruction ("X 하면 Y 해
줘" is a condition, not a hypothesis). A voice session's pass is booked three minutes after
it closes (`session_pass.VOICE_SETTLE`) and moved again by the rows of the next session,
the first that has a row within `NEAR_SESSION` of the close; never by a third, and never
past the close plus `NEAR_SESSION` plus `VOICE_SETTLE`. Typed chat every two minutes had
held it for as long as the chat went on. The ruling asked for the session before; the session after is read too,
because "기억해 줘" followed by "띄워 줘" in the next wake is the same exchange, and the
verifier, not code, still decides whether a later action is what the owner meant (in the
incident the next wake opened a wrong URL; it is shown, not bound).
*If wrong:* more text for the verifier per memory (bounded: 16 owner lines, 3 assistant
lines, 8 + 4 actions), and a pass up to 18 minutes later than before. A command run after
outside text came in is shown to the verifier, marked as such, and a `pending` save the
verifier supports on it **is promoted**: the label, read by the model, is the only thing
between that command and the save going into force. The assistant's own sentences from
then on are not shown, so they cannot do the same.

**R3. What the owner did is final.** No pass re-reads a row whose last status change was
the owner's (`status_by = 'owner'`: an admin Restore) or that they hushed (`no_mention`):
`Reflection._remembered` and `_rivals` skip it. The weekly consolidation no longer
re-kinds a `route = 'remember'` row without fresh owner words, nor expires one as stale:
week 1 had re-kinded a saved trait to a state with nobody's words, and week 8 would have
expired it.
*If wrong:* a saved state that really did end stays until the owner says so or presses
Outdated; its own `valid_until` still ends it.

**R7. Quality labels.** A spoken number or code ("4417", "010-1234-5678", "K2D2H4", "M4")
is `ok`, not `noise` with reason `too_short` (`quality._is_number_or_code`): two digits or
more, or letters and a digit. A lone digit ("1", "5.") and scraps such as "2 3 4" stay
noise. A voice session with a live action record of a call that changes something or
writes a memory is never relabelled `ambient` / `wake_mismatch` (`classify_session(acted=)`,
`session_acted`, `quality.ACTING_TOOLS`: remember, correct_memory, run_command, open_path,
write_file, notify, desktop, delegate_task, send_message, quiet_until, proactive_preference,
start_screen_share - the last four added in Task B's review round 2 - and every connected
server's tool): a polite
"그리고 이것도 벨라 기억해 줄래요?" had set the whole session aside and its save was
withdrawn without a verifier. A call that only looks (recall, see_screen, list_dir,
read_file, system_state, web_search, fetch_page) does not count: the model makes those on
its own, in a meeting it overheard too.
*If wrong:* a short digit-bearing transcript of a noise counts as words; it can still only
support a memory the verifier reads it as supporting. The cost of the `acted` scope: a
session where the owner only asked a question ("화면에 뭐 보여?") and the model only looked
is still judged by its sentences, and may be set aside as overheard; and a connected
server's read-only tool counts as acting, because whether it only read is not in the
action record.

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
  saved as replacing (`CONTRADICT_SYSTEM`) - not one saved in the same conversation (#27
  and #28 were said together) and not one the owner asked for (R1), which ends on their
  words only; a yes retires the old one as `superseded`
  pointing at the new one (live #6 "이직을 준비 중…" beside #27 "이직 준비를 중단…").
* A command that exited non-zero is not grounds (`_failed`).
*If wrong:* the contradiction call can retire a true older memory; it goes to `## 이력`
with "replaced by #N" and Restore brings it back. Every other item narrows what is lost.

Not done here: the voice-path minors of R10 and R4–R6, R8's other half and R9 (the
companion branch). R11's admin line is only the reason text on a
kept row; a pending row kept under R1 still has no "keep" button, only Wrong.

## Corrections (2027-01-01) — injection & durability

An audit of v0.1.104 against the owner's bar - "기억해 달라고 했으면 기억해야 한다" - found
that a memory saved correctly could still fail to be *applied*: lost from a voice call that
reconnected, outranked by an older instruction it had corrected, followed into a launch
that killed what it started, cut out of the prompt, or dropped from the mirror. These are
the rulings on that half (R4, R5, R6, R8 except `remember`'s `until` check, R9, and the voice
minors of R10). The verification half (R1-R3, R7, R10) is recorded separately. No frozen
file changed: not `daemon/memory/schema.sql`, not `daemon/tasks.py`, no protocol base file. One
protocol that is not frozen did: `StandingMemory` in `daemon/companion.py` gains
`bound_actions()`.

**R4. Instructions are ordered by when the owner said them.** `Store.active_instructions`,
the render of `data/memory/core.md` and the wake's block sort by `observed_at` (else `created_at`), never
`updated_at`, which a promote, an admin restore and a rebuild all move. The live case: #25
and #26 (said 16:00 and 16:02) restored at 16:07 had gone above #29 (said 16:06). A rebuild
dates a restored line just under the line above it in the file, and an admin restore of an
instruction whose replacement is still active returns 409, as a keyed fact's does. *If
wrong:* an instruction the owner re-said later without the model naming the old one in
`replaces` is still below an older one it contradicts - the order is when it was first said,
not when it was last confirmed.

**R5. A voice call runs on the standing memory as it is now.** The system instruction is
built again for every `new_session()` attempt, reconnects included: a socket the server ends
after ten minutes no longer comes back on minute zero's instructions. A change made while
the call is open - saved in it or by text, restored in the admin, ruled on by a pass - is
pushed as the whole list under `[상시 지시 갱신 …]` with `send_context`, only at a quiet
boundary (not while the model generates, a tool round is open, the owner speaks, or in the
seconds before an answer begins), checked at every turn boundary and every 2 s. A memory
that cannot be read is never sent as "everything withdrawn". The continuity header now says
manner comes from the persona *and the 상시 지시*, and that what the owner asked from now on
is in that list. *If wrong:* the update is `clientContent` mid-call, which a model may answer
aloud despite "이 글에는 대답하지 않는다", and each reconnect reads the store twice more.
**Voice latency is not measured** with either change: the rebuild per attempt is two indexed
reads, the poll one, but neither was timed through `VoiceConversation` on a real call.

**R6. A remembered launch works.** `run_command` refuses a bare `.command`/`.app` path with a
pointer to `open_path` (`daemon/tools/launch.py`), and a command stopped at its timeout says
the same; `open_path` starts it as a double-click does and owns nothing it starts. An
instruction is bound to the last `open_path`/`run_command` of its own conversation whose
target its words name (`StandingReader.bound_actions`), only when it is active, the owner's,
and asked for (a cue from R1's list in the quote or its evidence); the line shows it, a bare
launcher shown as the `open_path` it is to be followed with:
`→ open_path(target="/Users/…/start.command")`. The command gate does not hold that exact
call (tool and target; the model's `effect` label is not compared) for what was read since -
in a delegated task or a voice call marked by its continuity window - but a delete is held
all the same. `remember`'s description and the memory rules say a launch instruction names
`open_path`. *If wrong:* a call bound by a loose name match ("start.command" in the words,
a different `start.command` run in the same conversation) is shown and runs without a
question after a read; the owner asked for "this" in that conversation, and only the exact
target is exempt. The prompt wording is unmeasured.

**R8 (this half). Instruction text and caps.** No 400-character cut on an instruction line.
`_fit` skips a line that does not fit and keeps packing, and the note names the cut ids
("자리가 모자라 줄을 싣지 못한 지시: #12, #7 - 여전히 유효하다"); one long procedure no longer
takes every older instruction out with it. The recall tool labels an instruction hit `지시`.
A day word that is an instruction's own span - followed by 부터, 까지 or 만 - is written as a
date ("내일부터 요체로" → "1월 2일부터 요체로"); trigger words ("'오늘 일정' 하면") are left as
said. "오늘만" / "이번 주만" with no `until` ends that day or that Sunday. *If wrong:* a
procedure longer than the whole 2,000-character budget is never shown, only named; and
"내일까지" anchors the text but sets no end date (only the two "만" forms do).

**R9. Durability.**
* No `await` between a tier write's insert and its commit: `data/memory/core.md` is written on the loop.
  Before, another connection's write in that window failed "database is locked" after
  300 ms and was lost from the mirror (the owner's utterance, an action record). Cost:
  about 0.2 ms of loop per write for a live-size file on this Mac (`daemon/MEASURED.md`);
  not measured on a slow disk.
* Boot reconciles `data/memory/core.md` against the mirror even when the mirror has rows: a save whose
  mirror commit was lost (killed between fsync and commit) is put back instead of being
  dropped by the next rewrite. Run on a copy of the live snapshot it restored and withdrew
  nothing. Entities and persona rules are still restored only into an empty mirror.
* `reindex` matches a file's records to rows by (time, content) as a multiset, bounded by
  the count gap, so a record lost in the middle is the one restored, not the last one
  duplicated.
* Stamps carry three marks that `rebuild` reads back: `~YYYY-MM-DD` (`valid_until`),
  `먼저 꺼내지 않음` (`no_mention`) and `사장님 복원` (an owner's restore), only before the
  quoted words and never under `## 이력`. This widens §4's exception to 0022 §3: each mark
  can only end a row, hush it or keep the owner's own ruling - none raises a rank, changes
  whose words it is or brings an ended fact back. A line the owner deletes by hand under
  `## 상시 지시` is withdrawn (`removed from core.md by hand`, by the owner, into `## 이력`);
  a line they reword (similarity ≥ 0.6) replaces the one it was. Only when that heading is
  in the file.

  *If wrong:* a `~date` typed into the file now ends that line on that date, and a line lost
  from `## 상시 지시` by anything other than the owner - a bad merge, an editor that
  truncates - withdraws an instruction at the next boot, visibly, in `## 이력`.

**R10 (voice minors).** The fallback voice path (no prebuilt runtime, and `daemon voice`)
now books its session's pass and is seen by `open_voice()`, so a sweep cannot settle a call
still being spoken in. A session whose handshake fails is closed, not reported as open.

**Not done here, and why.** The audit's J8 (a contradiction saved without `replaces`), J9 (a
re-run pass undoing a restore), the remember-side `until` check and the rest of R10 belong to
the verification half. J11 (the default `pipeline` proactive judge sees no standing
instructions), J12 (a procedure saved as a fact lands in the fenced block), J13 (the admin
chat-test has no persona or standing block) and J14 (`remember` says "from your next reply"
while `VOICE_MANNER` says from the next sentence) are minor and had no ruling; they stand.

## Corrections (2027-01-01) — injection & durability, review round 1

The review of the section above found that the binding and the hand-edit reading could
each do the opposite of what the owner asked. Rulings final. No frozen file changed: no
schema change (the binding is frozen into the existing `evidence_actions` column), not
`daemon/tasks.py`, no protocol base file.

**R6, corrected: which call an instruction is bound to.** Not the last named call of the
conversation: a later run of another project's `start.command` in the same call took the
binding, and the exemption with it (the reviewer's probe). `StandingReader.bound_actions`
now takes a call the save cited (`evidence_actions`) before any other of its conversation;
within each, one whose whole target - or folder and file name - the words name before one
named by its file name alone; then the one nearest the moment the instruction was said.
When the conversation is settled (`Reflection.run_session`) the chosen call is appended to
the row's `evidence_actions` (`standing.freeze_bindings`), so a later run cannot move it. The
bound call keeps the `effect` it was run with: the gate's exemption is refused when that was
`delete` or the new call's label differs, and a launcher run as a delete is not turned into
an `open_path`. A row whose call cannot be read is logged and has none; a read that fails
costs the arrows, never the instruction list. The wake block shows the call as the chat
prompt and the voice opening do. *If wrong:* a call cited by the save is preferred even when
a better-named one ran just after it in the same breath.

**R9, corrected: a hand edit is the owner's only when the owner made it.** A line missing
from `## 상시 지시` used to withdraw the instruction whenever the file lacked it - an older
copy put back from a backup, or a render another process made from a mirror that had not
caught up, withdrew instructions the owner never touched. Every write of `data/memory/core.md`
now records the sha256 of what it wrote, first, in `data/memory/.core.md.written` (owner-only,
atomic). The file is read as the owner's edit only when it is not that text **and** is newer
than that record, and no line under `## 상시 지시` has a byte that did not decode (U+FFFD);
otherwise it is the daemon's own file behind the mirror and is rendered again, nothing
withdrawn. On a mirror that has memories, a line that did not decode is never restored as a
new row either. Hand edits are read only at the resident's boot (`_build_io`), not by
`daemon reindex` and not by a standalone `daemon voice`. Only the last hash is kept, not a
history: deleting the line said last gives back, byte for byte, the render from before it was
said, and a list of past hashes would read the owner's delete as a restored copy. In
neither reading does a line come back that the mirror has as an *ended* instruction
(review round 2): an older copy lists what was corrected since, and that line is neither
restored nor taken as a rewording of its correction. *If wrong:* what a restored older copy
does, exactly. With its old time (`cp -p`, a backup restore): nothing is withdrawn, nothing
ended comes back, a line the mirror never had is added, and the file is rendered again from
the mirror. With a fresh time (a plain `cp`): it is read as the owner's edit - every
instruction said since the copy, which it does not list, is withdrawn by the owner into
`## 이력` (`removed from core.md by hand`), every line it lists that the mirror has ended
stays ended, and a line the mirror never had is added. So a plain `cp` of yesterday's file
loses today's instructions (each recoverable from `## 이력` with the admin's restore) and
never revives what they had replaced. And until the daemon has written the file once after
this change there is no record, so no hand edit is read. A line the owner types back by
hand that matches an ended instruction is not read either: saying it again does that.

**R4, corrected: the order is when the owner last asked.** Instructions sort by the later of
`observed_at` and `last_confirmed_at` (`store.instruction_said`) in the prompt, in
`data/memory/core.md`, in the wake block and in a rebuild's dating. An older instruction said again
moves above the ones said in between; said again with `replaces`, it also ends the one it
names (it used to answer "already remembered" and drop `replaces`). A pass dates an
instruction by the latest message it cites, a fact still by the earliest. Since review round
2: confirming and ending are one rewrite of `data/memory/core.md`; `replaces` is checked against the
kind of the row the words matched, so a fact said again cannot end an instruction; and in a
conversation that has read somebody else's text a repeat ends nothing and moves no
instruction up - it answers that `replaces` was not applied, as a new save there waits.

**Smaller.** An update to a live call that could not be sent is recorded as untold, not as
the empty list, so "every instruction withdrawn" is sent again; a test drives the 2 s poll
with no turn boundary after the change. The note naming instructions that did not fit names
the first ones and "외 N개", within the ceiling - with hundreds cut it used to be longer than
the ceiling itself. `asks_to_remember` also reads "챙겨 둬/놔/줘", "꼭 기억" and "잊지 말고",
not when a question follows them; and since review round 2 "기억해," with a comma after it,
but not "저장해도 돼?", "저장해야 하나?", "메모해?" or a file's "저장해" ("이 파일 저장해
줘"). A call is bound only to an instruction that rule reads as asked for with its evidence -
`standing.asked_for`, which the passes read by too.

**`## 이력` is not capped, and what that costs.** Every ended memory stays in the file
(up to `ALL_ACTIVE`, 10,000 rows), and every tier write renders and writes all of it on the
loop. Measured on this Mac (`daemon/MEASURED.md`): about 3 ms per write at 1,000 history rows
(131 KB) and about 33 ms at 10,000 (1.3 MB), nearly all of it the render. Left uncapped
because the history is the source of truth for what the daemon used to believe; what the live
file's history grows by per month is not measured.

## Corrections (2027-01-01) — a pass never replaces the owner's save

**Found live in S9.** Once a session's pass could read the conversation before it, its own
wording of "아까 그거 기억해 줘" verified while the `remember` row the owner asked for did not,
and the pass replaced that row with its wording in 4 of 10 runs, dropping the "open_path" the
save carried (`daemon/MEASURED.md`).

**Ruled.** An asked save - a `remember` row `standing.asked_for` reads as asked for - that
verified, or that the owner has said again since, is immune to any pass (session, nightly,
weekly) acting on nothing the owner said after it: a proposal whose cited lines, less the
save's own evidence, are all at or before its `observed_at` - the save's own words never count
as after it (a spoken save's utterance is attached after the call), and citing them does not
excuse a later line cited beside them (review round 4). Such a proposal that names it in
`updates` or takes its key, or (same class) cites the words it was asked in and says the
same thing, is dropped as "already saved by the owner"; the weekly pass refuses a merge or
retirement of it on such words. "Says the same thing" (`Reflection._same_memory`): one of
the save's values, or as alike as a reworded line (`EDIT_SIMILARITY`) with every word of the
save still in it, so a one-word correction - "반말로" for "요체로", "대현" for "김대현" - is
not the same. One line can ask for two memories: the one `remember` missed is still stored.
What the owner says later is not immune: "이제부터 반말로", days after, ends the save by the
rule that an instruction replaces what was said before it. Nor is a save the verifier refused
and only kept as asked (`KEPT_ASKED`): a proposal about it (`_alike`) that verifies takes its
place - S10's "김대현 님" corrected to "대현 님" - but only one that corrects it
(`_corrects`, review round 4): a value or a word the save lacks. One that only rewords it or
says less, or whose only new word is a one-syllable sound-alike of the save's ("배현" for
"대현": same vowel and final), leaves the save as it is and is dropped as already saved -
what the owner asked for is kept when the transcript misheard it (R1). A Hangul number (세/네, 셋/넷)
is never a sound-alike, and a word counts as the same word with another ending only when what
differs is a particle or a verb ending (`_ENDINGS`): 민수/민지, 님/씨 and 1/2 are changes (round
5). None of this holds back a proposal that also cites something the owner said after the save:
with or without `updates`, verified or not, that is a correction and retires the save it is
about (`_alike`) rather than standing beside it. A later line counts as "said after" only when it bears on what
the sentence changes (`_moves`, round 6): not filler, and holding a word or value new in the
sentence ("반말로", "네", run.command), or naming a word or value it drops from the save ("님",
"반", start.command) together with a word that takes it out - 빼, 말고, 대신, 없이, 하지 마, 지워,
아니, 바꿔, 그만 (round 7): "님 빼고 그냥 대현이라고 불러" does, "start.command 잘 되네" does not.
A line with a word that puts something in another's place (바꿔, 말고, 대신, 아니, 하지 마, 그만,
빼) beside any word of the new sentence counts too: "3시로 바꿔" ends "3시 반" for "3시"; "3시
좋다" does not - and with no such line, a sentence on the save's words whose every word and value is
the save's (`_says_no_more`: "매일 3시에" of "매일 3시 반에") is already saved, not a second row;
another memory asked for in the same line has words of its own and is still stored. The line is
read as written and as spoken ("start dot command 말고").
"고마워" or "오늘 날씨 진짜 좋다" cited beside the save's words leaves it as it is. Words are
compared with spacing set aside (`_missing`: "대현님" is "대현 님", "띄워달라" is "띄워 달라"),
never by a substring of the text with its spaces taken out - "김대현" is still not "대현". Of two rows that read the same the night keeps
the owner's save, and of two saves the one that cites what was run. The verifier is shown,
for the save itself, the assistant sentence across the wake that its request points at - the
same one a pass's own proposal is shown (`Reflection._answered`), which is read off the rows
as they happened, never one a pass may not read.

**The conversation before, and outside text.** When a pass reads the conversation before, the
calls of this one are cut from the first outside text of either (`Reflection._grounds`), as
the assistant's sentences are: a page read there and an address opened here is the page's
address. A fact citing that conversation counts as this one's only beside a line of this one
that says something - not the wake word or "음 그리고" alone. A standing instruction is never bound to such
a call either, whatever road it took into force (`StandingReader._candidates`, round 4). A separator said aloud between two Latin words or digits - "dot"/
"닷"/"점", "slash"/"슬래시", "underscore"/"언더바", "dash"/"대시" - reads as its symbol when a
line is matched to a save's values, as written and as read (`spoken_symbols`: "start dot command"
holds start.command, and "open dash 2" still holds Dash),
and the verifier is told the same. `NEAR_SESSION` and `session_start` live in
`daemon/memory/sessions.py`, so the memory layer cuts with them without importing
`daemon.reflection`.

`asks_to_remember` reads "기억해:" before what it is to keep as it reads "기억해," (unless a
question follows), as it already read "기억해!", "기억해." and "기억해~"; "잊지 마?", "잊지
마요?" and "잊지 마세요?" are not requests.

**Not ruled out.** The night still writes a remembered "내일" out as a date
(`CuratedMemory.reword`): code, not a model's wording, and it changes no other value.

**Accepted, not fixed (review round 3, M4).** Voice continuity carries up to 120 minutes of
earlier rows into a session, but the window `_answered`, `_read_beside` and the outside cut
look back over is `NEAR_SESSION`, 15 minutes. A session 15-120 minutes back that read outside
text reaches the current session's model through continuity and falls outside both cuts, so a
value typed from it into a later call of the owner's is not seen as after an outside read.
Cost if wrong: an outside-derived argument could ground an instruction when the owner reuses
it 15-120 minutes later. The fix would be to compute the cut over the continuity window.
