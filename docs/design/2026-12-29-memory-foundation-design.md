# Memory foundation — facts that know their age, a door that checks who is talking

**Status:** design, approved by the owner · 2026-12-29
**Part 1 of 3.** Part 2 rebuilds proactivity on top of this; part 3 ingests Gmail and Slack.
Both depend on what this part adds, which is why it goes first.

## Why

The owner stopped using Daemon over Telegram because it "kept saying weird things". An
audit of the real data (`/Users/gimdaehyeon/Daemon/data`, 2026-08 → 2026-12) traced most
of them to proactivity, but the memory under it is wrong in ways part 2 cannot paper over:

- **Stale facts are served as present tense.** 7 of 18 active curated facts are
  time-bound ("이직을 준비 중", "Vertex 마이그레이션 진행 중", an 11-22 flight that has
  passed) and are injected undated into every turn (`daemon/companion.py:584`). In five
  months, supersession fired twice; nothing was ever retired for age.
- **Anything the microphone hears becomes the owner speaking.** Voice rows are stamped
  `origin='owner'` unconditionally (`daemon/voice/conversation.py:1272`). 126 of 731
  voice "user" rows (17%) contain no Hangul ("अल्लाह अल्लाह", "Give me a lap."); business
  meetings on 11-30 and 12-08 — other people's voices — are stored as the owner's and
  feed reflection, recall and `association` candidates.
- **Facts carry no evidence.** A curated fact cannot say which message it came from, so
  nothing can check it, show it, or retire it when its source is discredited.
- **Entities are wrong and duplicated.** `Kiwi` (the dog) is `person`, `UJET` and
  `UJET.cx` are two rows, the owner and the assistant are themselves entities.
- **Identity lives in the wrong tier.** The owner's name is a curated fact; the seed says
  "이름 + 님" without a name, so any path that does not read the curated tier invents
  one ("유노 님", "창근 님").

The products the owner wants Daemon to feel like (OpenAI dots, Pickle, Meta Muse) converge
on the same shape: a short curated sheet plus a dated log, both visible; durable facts
that cite their source and get *superseded* rather than overwritten; a verification step
before a fact is promoted. The research agrees and adds the sharpest constraint: most
memory errors are born at **write time**, and append-only memory under change scores
below having no memory at all (TEPA 2026; HaluMem 2025; MERIT 2026).

## Goals

1. A curated fact knows **what kind** it is (trait / state / event), **when** it was
   observed and last confirmed, **until when** it holds, and **which messages** support it.
2. Superseded and expired facts move to a visible **history**, never deleted; only
   current facts are injected, and states are injected **with their age**.
3. Every new fact is **checked against its cited messages** before it is stored.
4. Speech that is not the owner talking to Daemon is **marked at the door** and kept out
   of reflection, recall and candidates — but still kept in the log.
5. Entities have correct kinds, no duplicates, and the owner and the assistant are not
   "topics".
6. The owner's name and form of address are configuration, readable by every path.
7. A one-time cleanup of the existing store, shown to the owner before it is applied.
8. A small personal eval built from the real log, so each change is measured.

## Non-goals

- Changing how proactive candidates are generated, judged or delivered (part 2).
- Reading Gmail or Slack (part 3). This part only reserves the provenance they need.
- Replacing recall's ranking. Only filters are added (quality, role, current-only).
- Any external memory library (Mem0, Graphiti, Letta). Ruled out in the approaches below.

## Anti-goals — failures even if everything "works"

- **Losing anything the owner said.** The markdown log stays append-only and complete;
  quarantine is a label, never a deletion (CONTRACTS non-negotiable 1).
- **A model gaining a way to delete or promote facts through prose.** Control fields that
  retire or weight facts stay in sqlite columns (non-negotiable 3, `curated.py` docstring).
- **Hidden memory.** Everything injected about the owner must be readable in a file or the
  admin, including why it is there.
- **Silently dropping a real owner utterance** because a heuristic called it ambient. The
  door must err toward keeping; every label is visible and reversible.

## Constraints

- **Markdown is the source of truth; sqlite is a rebuildable mirror** (ADR 0002, 0011).
  Anything a rebuild cannot restore must be recorded as such, as `curated.py` already does
  for `importance` and `supersession_key`.
- **`daemon/memory/schema.sql` is frozen.** This design changes it. That is allowed and
  must be said: a new ADR (0022) records the change and the migration. Migrations are
  additive, via `Store._migrate` (current `SCHEMA_VERSION = 9`); widening a CHECK is a
  table rebuild, as v9 did for `proactive_candidates`.
- **`daemon/tasks.py` is frozen.** The verification and consolidation calls route as
  `Task.REFLECTION`; no new Task.
- Tests stay keyless and offline; `tests/test_reachable.py` must stay green (new classes
  constructed by the app, new arguments declared in `PENDING_WIRING` until wired).
- The owner is Korean-first: every classifier and prompt is tested on Korean.

## Approaches considered

| | What | Trade-off |
|---|---|---|
| **(가) Evolve the current tiers — chosen** | Keep `core.md` + `memory_entries`, log + `messages`, entity notes. Add kind / dates / evidence columns, a history section, a verification call, a quality label at capture, a consolidation pass, a generated profile view. | Reuses reindex, the admin Memory tab, tests and the ADR trail. Costs a frozen-schema change, made openly. |
| (나) Rebuild as Muse-style files | `USER.md`, `MEMORY.md`, `memory/bank/{circumstances,experiences,preferences}`, a claims table, an hourly verifier. | Closest to Muse, but rewrites nearly every memory path for the same capabilities (가) reaches incrementally. Higher risk, no extra benefit identified. |
| (다) Adopt Mem0 / Graphiti | Hand fact lifecycle to a library. | Independent benchmarks show these do not beat BM25 or plain RAG (MemoryAgentBench 2025; PersonaMem). Breaks markdown-first. Rejected. |

The owner picked (가).

## Design

### 1. The door: a quality label on every message

New column `messages.quality TEXT NOT NULL DEFAULT 'ok' CHECK (quality IN ('ok','ambient','noise'))`
plus `quality_reason TEXT` (short machine reason, e.g. `no_hangul`, `meeting_session`).

- **Set at capture, deterministically**, for voice `user` rows; text rows stay `ok`.
  Rules (thresholds are the builder's, tuned on the real log — see §8):
  - `noise`: no Hangul and not plausible English (the 126 rows), or under a few characters
    with no content word.
  - `ambient`: the session looks like a conversation Daemon is overhearing — e.g. a long
    run of user turns that never address Daemon, multiple speakers, or a session opened by
    a wake match whose transcript does not start with the wake word (the `연락` false
    trigger on 11-27).
- **What a label does:** `ambient`/`noise` rows are excluded from reflection input,
  `association` candidates, recall results and entity extraction. They stay in the
  markdown log and the mirror, shown greyed in the admin with the reason, and the owner
  can flip a label (owner-set labels are sticky; the classifier never overrides them).
- **Backfill:** the migration labels existing rows with the same rules and records counts.
- **Labels survive a rebuild** *(builder's-check call)*. A rebuild cannot re-run the
  classifier: `reindex.py` restores every row as `interactive`/`text`, so voice rows are
  unrecognisable afterwards, and owner flips are things the owner did (non-negotiable 1).
  So every non-`ok` label and every owner flip is also written, by code, to a sidecar
  `memory/quality.jsonl` keyed by `(log_file, ts, sha1(content))`; `reindex` reads it back.
  The log file format is unchanged and the label never enters the prose a model reads.

### 2. Facts that know their age

New columns on `memory_entries`:

| Column | Meaning |
|---|---|
| `kind` | `trait` (stable: name, dog, birthday), `state` (true for now: job search, a project in progress), `event` (happened once: a meeting, a flight) |
| `observed_at` | when the supporting message was said |
| `last_confirmed_at` | last time a message re-supported it (initially = `observed_at`) |
| `valid_until` | optional hard end (a flight date, a deadline) |
| `evidence` | JSON array of `messages.id` that support it (owner-origin, `quality='ok'`) |
| `source` | `conversation` now; reserves `gmail`, `slack`, `calendar`, `owner_correction` for part 3 and §6 |
| `status` | widened to `active` / `retired` (superseded) / `expired` (aged out) |

Rules:

- **Events are not curated** *(builder's-check call)*. Reflection's `event` output is
  dropped from the curated tier (it may still update an entity note); the episodic log,
  searched by recall, is the record. Existing event-like facts (#20) are retired to
  `## 이력` with reason `event` by the §8 cleanup. So `kind` on a stored row is only
  `trait` or `state`.
- **Injection** (`companion.py`): traits plain; states with their age when older than a
  threshold — e.g. "이직을 준비 중 (9월 초 기준, 이후 확인 안 됨)"; expired/retired never.
- **Expiry is deterministic**: `valid_until` in the past → `expired`. States not confirmed
  for N days (builder's call, start ~45) are *not* auto-expired; they are rendered as
  unconfirmed and queued for the consolidation pass (§4).
- **Markdown** (`core.md`): two sections. `## 지금` holds active facts, each bullet ending
  in a short human-readable stamp (`— 상태, 9/2 확인`). `## 이력` holds retired/expired
  facts with dates and what replaced them.
- **The stamp is display-only** *(builder's-check call)*: `rebuild` strips it and never
  reads it back, so CONTRACTS non-negotiable 3 ("never encode origin/importance/dates as
  markdown" — i.e. never let prose *set* them) is kept as written, and a hand-edited date
  cannot expire a fact. `kind`, the dates, `evidence`, `supersession_key` and `importance`
  are columns-only; a rebuild restores bodies with `kind=NULL` (rendered and treated as
  `state`, unconfirmed) — recorded, the same trade `importance` already makes. History
  bullets are restored as `retired` rows so `## 이력` survives a rebuild.

### 3. Verified before stored

Reflection's fact output gains `kind`, `valid_until` (optional) and `evidence` — ids drawn
from the rows it was shown (it already sees one day's rows; ids are added to the
transcript it reads). Then:

1. **Deterministic checks**: every cited id exists, is in that day's rows, is
   `role='user'`, `origin='owner'`, `quality='ok'`. A fact with no surviving evidence is
   dropped and logged as a problem in the reflection artifact.
2. **Verification call** (`Task.REFLECTION`, one call per night over the batch): for each
   candidate fact, the cited messages verbatim → "supported / not supported / supported
   only as a plan or joke". Only `supported` facts are stored; the rest are listed in the
   artifact. Plans become `state` with a `valid_until` if dated, never `trait`.
3. Supersession keeps working as today (key or `updates`), and now also stamps the
   retired row with `superseded_by` and moves it to `## 이력`.

### 4. Consolidation: a pass that sees the whole sheet

The nightly pass only sees one day, so it can only update a fact that day's talk touches
(`reflection.py:_known_facts`). A **weekly consolidation call** (Monday, beside persona
evolve; `Task.REFLECTION`) sees every active fact with its kind, age and evidence snippets,
plus the last 7 days of `ok` owner rows, and proposes per fact: keep / confirm (new
evidence id) / retire as superseded (by which) / expire / merge duplicates / re-kind.
Proposals are applied by code with the same evidence checks as §3; nothing is deleted.
Each run writes an artifact the admin shows ("이번 주 정리: 3개 만료, 1개 병합").

**This overrides ADR 0010** *(builder's-check call, from the owner's standing preference
for autonomous writes except permanent deletion)*. 0010 lets a fact be retired only when a
successor is written, because the worst memory failure is one that is not announced. Here
consolidation may retire, expire and merge with no successor, applied automatically — but
every change is announced (artifact + admin history with the reason and the model's
evidence), reversible with one admin action ("되살리기"), and limited per run (builder's
number, start at 5 retirements/expiries a week) so a bad run cannot empty the sheet.
Model-chosen `valid_until` must be backed by a cited message that names the date.
ADR 0022 records both the schema change and this override of 0010.

### 5. Entities

- `entities.kind` gets a fixed vocabulary: `person`, `pet`, `organization`, `project`,
  `place`, `topic`, plus two reserved kinds `self` (the owner) and `assistant` (Daemon).
- Reflection may **re-kind** an entity (with evidence) and the consolidation pass may
  **merge** duplicates: the loser's note is appended under the winner's, the loser row
  keeps a `merged_into` pointer, links are repointed. Names become aliases.
- Entities sourced only from `ambient` rows are not created; existing ones are flagged.
- `self` / `assistant` / `place` are never eligible as proactive topics — part 2 reads
  this flag; this part only provides it.

### 6. Identity and corrections

- **Owner profile in config**: `DAEMON_OWNER_NAME` and `DAEMON_OWNER_ADDRESS_FORM`
  (e.g. `대현 님`), editable in the admin Settings, injected by `companion.py` and
  available to every path (chat, voice, proactive judge). The seed stays owner-authored
  (ADR 0019) and is not rewritten.
- **Correction loop**: the admin Memory tab gets per-fact actions — *틀렸어* (retire, reason
  `owner_correction`) and *지났어* (expire).
- **Corrections in chat take effect in the same conversation** *(owner's decision)*. A
  builtin tool `correct_memory(fact_id, action: "expire"|"retire", note)` lets the model act
  on an owner-stated correction ("그거 이제 아니야") at once; the next turn's injection no
  longer carries the fact. Bounds: callable only in a turn whose user message is
  `origin='owner'` (the origin gate — never from proactive, reflection, tool output or an
  `ambient`/`noise` row); it only expires/retires, never creates, edits or deletes; the
  triggering message id is stored as evidence; it is undoable from admin history. It is the
  only model-reachable path that changes a curated fact's status outside reflection, and it
  is listed as such in ADR 0022. Reflection still records the correction as a
  `source='owner_correction'` fact that night, so the history shows what replaced what.
  Corrections are themselves facts with evidence, so they show in history.

### 7. The profile view (`USER.md`)

A generated, read-only file `memory/USER.md`, rebuilt by the consolidation pass from active
facts: 기본 정보 / 일·커리어 / 관계 / 관심사 / 지금 진행 중 (states, with ages). Shown at the
top of the admin Memory tab. It is a *view*, not a second store: corrections go through §6,
never by editing this file (the header says so, as `core.md`'s does).

### 8. One-time cleanup of the existing store

A command (`daemon memory review`, dry-run by default) runs §1 backfill, §3 checks against
existing facts (evidence reconstructed by search where possible; unsupported facts are
*flagged*, not removed), §4 consolidation, and §5 entity fixes, and prints the proposed
changes. Applied only with `--apply`, after the owner has read it; every change is a
retire/expire/merge with a reason, reversible from history.

Expected on today's data (from the audit — the check that the design works):
fact #21 (11-22 flight) → expired; #20 (kick-off meeting) → event, leaves the injected
tier; #2 merges into #5; the 5 remaining time-bound states carry ages; `Kiwi` → `pet`;
`UJET`+`UJET.cx` merged; ≥100 of the 126 no-Hangul voice rows labelled `noise`; the
09-09, 11-27, 11-30 and 12-08 sessions labelled `ambient`.

### 9. Personal eval

`evals/memory_personal.py` with a hand-checked set of ~100 items drawn from the real log
(kept in the data dir, not the repo — it is the owner's life): changed facts (answer must
be the current value; stale scored separately from wrong), abstention (never said → "모름"),
temporal ("언제…"), should-not-mention (neutral prompts where any personal memory is a
failure), and a fact-store precision audit (random curated facts vs. their evidence).
Reported per category, run before and after each change. Keyless suite unaffected.

## Decided by the owner

- Approach (가): evolve the current tiers rather than rebuild or adopt a library.
- Order: this foundation → proactivity → Gmail/Slack.
- Gmail and Slack will be **ingested continuously but tagged by source**, and only items
  about the owner (their schedule, commitments, tasks) become facts (part 3; §2 reserves
  `source` for it).
- Proactivity (part 2) will speak several times a day, smartly — not briefing-only.
- A correction said in chat takes effect within that conversation (§6).
- Accepted as proposed after the builder check: consolidation acts without per-change
  approval but announced, reversible and capped (§4, overrides ADR 0010); quality labels in
  a sidecar file (§1); events out of the curated tier (§2); `core.md` stamps display-only (§2).

## Left to the builder

- Exact thresholds for `noise`/`ambient`, the state-staleness window, the age-render
  threshold — tuned on the real log, with counts reported.
- Column names and the migration's table-rebuild mechanics (follow the v9 precedent).
- Prompt wording for the verification and consolidation calls; whether verification is one
  batched call or one per fact (cost vs. accuracy), measured.
- How the admin renders history and labels, within the existing retro, English-only UI.
- Splitting this into PRs; suggested order: §1 door → §2 schema + rendering → §3
  verification → §6 identity → §5 entities → §4 consolidation + §7 view → §8 cleanup,
  with §9 built first so every step is measured.
