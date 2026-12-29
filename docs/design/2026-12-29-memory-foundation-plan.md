# Memory Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Curated facts that carry kind, dates and evidence and age out visibly; a quality label at the door so overheard speech never becomes the owner's memory; verification before storage; owner corrections that take effect mid-conversation.

**Architecture:** Evolve the existing tiers (spec approach (가)). One additive schema migration (v9 → v10) carries every new column; markdown stays the source of truth, with a sidecar `memory/quality.jsonl` for labels and a two-section `core.md` (`## 지금` / `## 이력`). New model calls route as `Task.REFLECTION`. Only `daemon/app.py` wires implementations.

**Tech Stack:** Python 3.13, sqlite (STRICT tables, FTS5), pydantic-settings, FastAPI admin, pytest, ruff.

**Spec:** `docs/design/2026-12-29-memory-foundation-design.md` — read it in full before any task; section numbers below (§1…§9) refer to it.

## Global Constraints

- Read `CLAUDE.md`, `docs/CONTRACTS.md`, `daemon/CLAUDE.md`, `tests/CLAUDE.md` first. Breaking a contract loses user data.
- Markdown first, then mirror (non-negotiable 1). Nothing the owner said is ever deleted; labels and statuses only.
- Prose never *sets* control fields (non-negotiable 3): `core.md` stamps are display-only, stripped on rebuild.
- `daemon/memory/schema.sql` is frozen: changed here only via Task 1 with ADR 0022. `daemon/tasks.py` is not changed.
- Only `daemon/app.py` imports implementations (layering rule).
- Tests: no network, keys, mic or speaker; nothing may hang (bound waits); Korean cases; cover failure paths. `tests/test_reachable.py` stays green — new classes go in `PENDING_CLASSES` until wired, new constructor args in `PENDING_WIRING`.
- Admin UI copy is English-only (Silkscreen has no Hangul).
- Gates before every commit: `timeout 600 python3 -m pytest -q`, `python3 -m ruff check .`, `python3 scripts/check_docs.py`.
- Never bare `git stash`. No heredocs in Bash. Commit by path.
- Status vocabulary, exact: `messages.quality ∈ {ok, ambient, noise}`; `memory_entries.status ∈ {active, retired, expired}`; `memory_entries.kind ∈ {trait, state}` or NULL (rebuilt); `source ∈ {conversation, gmail, slack, calendar, owner_correction}`; entity kinds `{person, pet, organization, project, place, topic, self, assistant}`.

## Review Focus

1. **Mixed Korean/English owner speech** ("Kubernetes 배포 어때?", "OK 고마워") must stay `ok`; only Hangul-free *and* implausible-English rows are `noise`. Pinned in Task 2.
2. **`daemon reindex` after the owner has flipped labels and retired facts** must restore the flips and `## 이력` exactly. Pinned in Tasks 2 and 3.
3. **A fact whose `valid_until` passed while the daemon was down** must not be injected on the first turn after boot, before any nightly pass. Pinned in Task 3.
4. **`correct_memory` reached from a non-owner turn** (proactive, tool output, an `ambient` voice row) must refuse without changing anything. Pinned in Task 7.
5. **Migrating the real v9 database** (1,000s of rows, a WAL alongside) keeps every row and labels the backfill; a v10 file opened by a v9 build fails loudly (existing guard). Pinned in Task 1.

---

### Task 0: Personal eval harness (§9)

**Files:**
- Create: `evals/memory_personal.py`
- Modify: `evals/CLAUDE.md` (one entry)
- Test: `tests/test_eval_memory_personal.py`

**Interfaces:**
- Produces: `load_items(path: Path) -> list[EvalItem]`; `EvalItem(category: Literal["changed","abstain","temporal","no_mention"], prompt: str, expected: str, stale: str | None)`; `score(item: EvalItem, answer: str) -> Literal["correct","stale","wrong","abstained"]`; `audit_facts(store: Store, n: int, seed: int) -> list[tuple[Row, list[Row]]]` (fact, its evidence rows); CLI `python3 -m evals.memory_personal --items <data>/evals/memory_personal.jsonl [--audit-facts 20] [--json]`.
- The item file lives in the data dir, never the repo. A `--draft` flag writes candidate items mined from the log (supersessions, dated plans) for the owner to hand-check.

- [ ] **Step 1: Write failing tests** — `test_score_marks_the_old_value_as_stale_not_wrong` (item expected "퇴사 후 휴식 중", stale "이직 준비 중", answer containing the stale value → `"stale"`), `test_abstain_item_rewards_saying_unknown` (answer "모르겠어요" → `"correct"`), `test_no_mention_fails_on_any_personal_fact` (answer mentioning "키위" → `"wrong"`), `test_audit_returns_evidence_rows` (tmp store, fact with `evidence=[id]` after Task 1 — mark `xfail(strict=True)` until Task 1 lands), `test_load_rejects_unknown_category`.
- [ ] **Step 2: Run** `timeout 120 python3 -m pytest tests/test_eval_memory_personal.py -q` — FAIL (module missing).
- [ ] **Step 3: Implement** `evals/memory_personal.py`. The answering side calls the real companion text path the way `evals/golden_set.py` does; report per-category counts plus run conditions (model, date, item count) as `evals/CLAUDE.md` requires.
- [ ] **Step 4: Run** the test file — PASS (audit test xfail).
- [ ] **Step 5: Commit** `evals: a personal memory eval that scores stale apart from wrong`.

### Task 1: Schema v10 + ADR 0022 (§1, §2, §5, constraints)

**Files:**
- Modify: `daemon/memory/schema.sql`, `daemon/memory/store.py` (`SCHEMA_VERSION`, `_migrate`)
- Create: `docs/adr/0022-facts-carry-age-and-evidence.md`; Modify: `docs/adr/README.md`, `docs/adr/0010-supersession-needs-an-id-not-a-name.md` (status line: "partly superseded by 0022")
- Test: `tests/test_store_migration.py` (extend existing migration tests if present — grep `_migrate` in `tests/`)

**Interfaces:**
- Produces columns (all additive, defaults keep old rows valid):
  - `messages`: `quality TEXT NOT NULL DEFAULT 'ok' CHECK (quality IN ('ok','ambient','noise'))`, `quality_reason TEXT`, `quality_by TEXT NOT NULL DEFAULT 'classifier' CHECK (quality_by IN ('classifier','owner'))`.
  - `memory_entries`: `kind TEXT CHECK (kind IS NULL OR kind IN ('trait','state'))`, `observed_at TEXT`, `last_confirmed_at TEXT`, `valid_until TEXT` (local date `YYYY-MM-DD`), `evidence TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(evidence))`, `source TEXT NOT NULL DEFAULT 'conversation' CHECK (source IN ('conversation','gmail','slack','calendar','owner_correction'))`, `status_reason TEXT`, `status_by TEXT`; `status` CHECK widened to `('active','retired','expired')` — a table rebuild, following the v9 `proactive_candidates_v9` precedent, recreating FTS triggers and both indexes.
  - `entities`: `merged_into INTEGER REFERENCES entities (id)`, `aliases TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(aliases))`.
- ADR 0022 records: the schema change; that consolidation and `correct_memory` retire/expire without a successor (overriding 0010) and why (announced, reversible, capped at 5/run); that kind/dates are columns-only and stamps are display-only.

- [ ] **Step 1: Write failing tests** — `test_v9_file_migrates_to_v10_keeping_every_row` (build a v9 db with messages, 3 memory_entries incl. one retired with `superseded_by`, entities; migrate; counts equal, `superseded_by` intact, FTS `MATCH` still finds a body, new columns at defaults), `test_status_accepts_expired_after_migration`, `test_quality_rejects_unknown_value`, `test_fresh_db_is_v10`.
- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement** schema + `_migrate` branch for `found < 10`; write ADR 0022 and the README/0010 lines.
- [ ] **Step 4: Run** the tests, then the whole suite — PASS. Also run once against a *copy* of the real db made with `sqlite3 <src> ".backup <dst>"` (not `cp`: the WAL would be lost) and report row counts before/after.
- [ ] **Step 5: Commit** `memory: schema v10 - facts carry kind, dates and evidence; messages carry a quality label (ADR 0022)`.

### Task 2: The door — quality labels (§1)

**Files:**
- Create: `daemon/memory/quality.py`
- Modify: `daemon/memory/store.py` (`insert_message` gains `quality`, `quality_reason`; new methods below; `messages_for_day` filters `quality = 'ok'`), `daemon/memory/recall.py` (keyword + vector lanes skip non-`ok`), `daemon/memory/reindex.py` (re-apply sidecar), `daemon/companion.py` (`record` classifies voice user rows), `daemon/voice/conversation.py` (call the session hook at session end), proactive `association` candidate source query (grep `association` in `daemon/proactive/`), `daemon/admin/routes.py` + `static/index.html` (greyed rows with reason, flip control)
- Test: `tests/test_quality.py`, additions to `tests/test_reindex.py`, `tests/test_recall.py`, `tests/test_admin.py`

**Interfaces:**
- Produces (`daemon/memory/quality.py`):
  - `Quality = Literal["ok", "ambient", "noise"]`
  - `classify_utterance(text: str) -> tuple[Quality, str | None]` — reasons `"no_hangul"`, `"too_short"`.
  - `classify_session(turns: Sequence[tuple[int, str, str]]) -> dict[int, tuple[Quality, str]]` — input `(message_id, role, content)` in order; returns only rows to relabel `ambient`; reasons `"meeting_session"`, `"wake_mismatch"`.
  - `QualitySidecar(data_dir: Path)`: `record(log_file: str, ts: str, content: str, quality: Quality, reason: str | None, by: Literal["classifier","owner"]) -> None` (append JSONL, fsync, private perms like other data files), `load() -> dict[str, tuple[Quality, str | None, str]]`, `@staticmethod key(log_file, ts, content) -> str` = `f"{log_file}|{ts}|{sha1(content)}"`. Only non-`ok` labels and owner flips are written.
- Produces (`Store`): `set_message_quality(message_id: int, quality: Quality, reason: str | None, *, by: Literal["classifier","owner"]) -> bool` — returns False and changes nothing when the row is `quality_by='owner'` and `by='classifier'`; `voice_session_rows(since: datetime) -> list[Row]`.
- Produces (`Companion`): `async label_voice_session(since: datetime) -> int` (number relabelled).
- Thresholds are the builder's: tune on the real log and put the counts in the PR (target from §8: ≥100 of 126 Hangul-free voice rows `noise`; the 09-09, 11-27, 11-30, 12-08 sessions `ambient`; zero owner-addressed sessions labelled).

- [ ] **Step 1: Write failing tests** —
  - `test_hindi_chant_is_noise` ("अल्लाह अल्लाह" → `("noise","no_hangul")`), `test_english_fragment_is_noise` ("Give me a lap."), `test_mixed_korean_english_is_ok` ("Kubernetes 배포 어때?", "OK 고마워" → `ok`) — Review Focus 1.
  - `test_meeting_session_is_ambient` (12 user turns about a 호반건설 kick-off that never address 벨라 → all `ambient`), `test_session_addressing_bella_stays_ok`, `test_wake_mismatch_session_is_ambient` (first transcript doesn't contain the wake word).
  - `test_owner_flip_is_sticky` (owner sets `ok`; classifier `set_message_quality(...,"noise",by="classifier")` returns False).
  - `test_reflection_input_excludes_ambient` (`messages_for_day` drops it), `test_recall_never_returns_noise_rows`.
  - `test_reindex_restores_labels_and_owner_flips` — Review Focus 2: write rows, label two, owner-flip one, delete db, `reindex` → same three labels, same `quality_by`.
  - `test_admin_flip_writes_sidecar_and_row`.
- [ ] **Step 2: Run** `timeout 300 python3 -m pytest tests/test_quality.py -q` — FAIL.
- [ ] **Step 3: Implement** the module, store methods, filters, sidecar write-through (sidecar first, then row — markdown-side first), reindex re-apply, admin flip (`PATCH /admin/api/messages/{id}/quality {quality}`), and the backfill command path used by Task 10 (`label_backfill(store, sidecar) -> dict[Quality,int]`, in `quality.py`, no wiring yet).
- [ ] **Step 4: Run** the new tests then the whole suite — PASS.
- [ ] **Step 5: Commit** `memory: speech that is not the owner talking to the daemon is labelled at the door`.

### Task 3: Facts that know their age — store + `core.md` (§2)

**Files:**
- Modify: `daemon/memory/store.py`, `daemon/memory/curated.py`, `daemon/app.py` (call `expire_due` at boot)
- Test: `tests/test_curated.py`, `tests/test_store.py`

**Interfaces:**
- Consumes: Task 1 columns.
- Produces (`Store`):
  - `insert_entry(...)` gains keyword args `kind: str | None = None, observed_at: datetime | None = None, evidence: Sequence[int] = (), source: str = "conversation", valid_until: str | None = None`; `last_confirmed_at` = `observed_at`; supersession additionally sets `status_reason='superseded'`.
  - `set_entry_status(entry_id: int, status: Literal["active","retired","expired"], *, when: datetime, reason: str, by: Literal["owner","consolidation","correction","expiry","review"], commit: bool = True) -> bool` — False if no row or already in that status; `active` = restore.
  - `confirm_entry(entry_id: int, message_id: int, when: datetime) -> None` (append evidence, bump `last_confirmed_at`).
  - `expire_due(today: str, *, commit: bool = True) -> list[int]` — `valid_until < today` → `expired`, reason `"valid_until"`, by `"expiry"`.
  - `history_entries(limit: int = 200) -> list[Row]` (retired + expired, newest first).
  - `active_entries` unchanged in signature but excludes rows with `valid_until < local today` even before `expire_due` ran (Review Focus 3).
- Produces (`curated.py`):
  - `render(active: list[Row], history: list[Row], *, today: date) -> str` — header, `## 지금` bullets `- {body} — {stamp}`, `## 이력` bullets `- {body} — {status_word} {M/D}{, → #{superseded_by}}`.
  - `stamp(row: Row, today: date) -> str` — trait: `"성향"`; state: `"상태, {M/D} 확인"`; NULL kind: `"상태, 확인 안 됨"`.
  - `parse(text: str) -> ParsedCore` with `ParsedCore(active: list[str], history: list[str])`; strips ` — …` stamps; a file without section headings parses all bullets as active (v9 files).
  - `CuratedMemory.set_status(entry_id, status, *, reason, by, now) -> bool` — same three-step markdown-first ordering as `add`.
  - `rebuild` restores history bullets as `retired` rows with `status_reason='rebuilt'`.

- [ ] **Step 1: Write failing tests** — `test_render_puts_retired_and_expired_under_history`, `test_stamp_for_state_shows_last_confirmed_date` (`"상태, 9/2 확인"`), `test_parse_strips_stamp_and_never_reads_dates` (hand-edit a stamp's date; rebuild; `valid_until`/`kind` stay NULL), `test_old_v9_core_md_parses_as_active`, `test_expire_due_moves_past_valid_until`, `test_past_valid_until_is_not_injected_before_expire_due_runs` (Review Focus 3), `test_set_status_restore_returns_fact_to_active`, `test_set_status_writes_markdown_before_commit` (make the write raise → mirror unchanged), `test_rebuild_keeps_history` (Review Focus 2).
- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement**; call `store.expire_due(local_today)` once in app startup before the first turn.
- [ ] **Step 4: Run** tests + suite — PASS.
- [ ] **Step 5: Commit** `memory: facts know their kind and age, and a fact that ended moves to history instead of vanishing`.

### Task 4: Injection with ages and ids (§2, §6)

**Files:**
- Modify: `daemon/memory/recall.py` (`_curated_item` carries `kind`, `last_confirmed_at`, `entry_id`), `daemon/companion.py` (`render_recall` curated lines)
- Test: `tests/test_companion.py` (or wherever `render_recall` is tested — grep)

**Interfaces:**
- Produces: `fact_line(item: RecalledItem, now: datetime) -> str` in `companion.py`: `"- [#{id}] {body}"` for traits and fresh states; `"- [#{id}] {body} ({M}월 {D}일 기준, 이후 확인 안 됨)"` for states older than `STATE_AGE_RENDER_DAYS = 14`. The `[#id]` is what `correct_memory` (Task 7) takes. Untrusted-origin prefix kept.
- Constants in `companion.py`: `STATE_AGE_RENDER_DAYS = 14`.

- [ ] **Step 1: Write failing tests** — `test_trait_renders_plain_with_id`, `test_old_state_renders_with_its_age` (state confirmed 2026-09-02, now 2026-12-29 → contains `"9월 2일 기준, 이후 확인 안 됨"`), `test_fresh_state_has_no_age`, `test_untrusted_fact_keeps_its_prefix`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** + suite — PASS.
- [ ] **Step 5: Commit** `memory: a state is injected with how old it is`.

### Task 5: Verified before stored (§3)

**Files:**
- Modify: `daemon/reflection.py` (prompt, `Fact`, `_clean`, `_transcript`, `_apply`), `daemon/memory/curated.py` (`add` forwards new kwargs)
- Test: `tests/test_reflection.py`

**Interfaces:**
- Consumes: Task 3 `insert_entry` kwargs, Task 2 `quality` column.
- Produces:
  - `Fact` gains `kind: Literal["trait","state","event"] = "state"`, `evidence: tuple[int, ...] = ()`, `valid_until: str | None = None`.
  - `_transcript` prefixes each row with `[#<messages.id>]`.
  - `_check_evidence(facts: tuple[Fact, ...], rows: list[Row], problems: list[str]) -> tuple[Fact, ...]` — keep a fact only if ≥1 cited id is in `rows` with `role='user'`, `origin='owner'`, `quality='ok'`; drop cited ids that fail; `event` facts are dropped from the curated path here (problem line `"event, not curated: …"`); a `valid_until` survives only if a surviving cited message contains a date expression (builder picks the matcher; Korean "11월 22일", "다음주 금요일" resolved against the message ts).
  - `async _verify(facts: tuple[Fact, ...], rows_by_id: dict[int, Row], problems: list[str]) -> tuple[Fact, ...]` — one batched `Task.REFLECTION` call; reply JSON `{"verdicts": [{"i": 0, "verdict": "supported" | "unsupported" | "plan_or_joke"}]}`; keep `supported`; `plan_or_joke` becomes `kind="state"` only if it has a `valid_until`, else dropped; a malformed reply keeps nothing and logs a problem (fail closed).
  - Artifact lists dropped facts and why.

- [ ] **Step 1: Write failing tests** (scripted fake gateway, as existing reflection tests do) — `test_fact_citing_an_ambient_row_is_dropped`, `test_fact_citing_assistant_row_is_dropped`, `test_fact_with_no_evidence_is_dropped`, `test_event_is_not_curated`, `test_unsupported_verdict_is_not_stored`, `test_malformed_verify_reply_stores_nothing`, `test_valid_until_needs_a_dated_message`, `test_supported_fact_stores_kind_evidence_and_observed_at`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** + suite — PASS.
- [ ] **Step 5: Commit** `reflection: a fact is checked against the words it cites before it is kept`.

### Task 6: Owner identity in config (§6)

**Files:**
- Modify: `daemon/config.py` (`owner_name`, `owner_address_form`, aliases `DAEMON_OWNER_NAME`, `DAEMON_OWNER_ADDRESS_FORM`, default `""`), `daemon/admin/settings_io.py` + `routes.py` (editable), `daemon/admin/static/index.html` (two fields, English labels), `daemon/companion.py` (`owner_block`), the proactive judge prompt builder (grep `PROACTIVE_JUDGE` callers)
- Test: `tests/test_config.py`, `tests/test_admin.py`, `tests/test_companion.py`, judge test file

**Interfaces:**
- Produces: `Companion.owner_block() -> str` — `""` when both empty, else `"주인: {name}. 부를 때는 '{address_form}'."` (address form falls back to `f"{name} 님"`); prepended inside `persona()` (so voice gets it) and passed to the judge prompt.

- [ ] **Step 1: Write failing tests** — `test_owner_fields_default_empty`, `test_patch_sets_owner_name_and_survives_restart` (mirror the voice-id admin test), `test_persona_carries_owner_address`, `test_judge_prompt_carries_owner_address`, `test_empty_owner_adds_nothing`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** + suite — PASS.
- [ ] **Step 5: Commit** `persona: the owner's name and how to address them are settings every path reads`.

### Task 7: Corrections — `correct_memory` tool + admin actions (§6)

**Files:**
- Create: `daemon/tools/memory_tool.py`
- Modify: `daemon/app.py` (wire into the tool list for text and voice), `daemon/admin/routes.py` + `static/index.html` (Memory tab: per-fact `wrong` / `outdated` / `restore`, history section), `tests/test_reachable.py` (pending entries while unwired)
- Test: `tests/test_memory_tool.py`, `tests/test_admin.py`

**Interfaces:**
- Consumes: `CuratedMemory.set_status` (Task 3), `[#id]` in injection (Task 4).
- Produces: `class CorrectMemory` with `spec = ToolSpec(name="correct_memory", …)`, params `{fact_id: integer, action: "expire" | "retire", note: string}`, `__init__(self, curated: CuratedMemory, store: Store)`, `preview(arguments) -> str`, `async run(arguments) -> str`. `retire` = "that was never true" (reason `owner_correction`), `expire` = "no longer true" (reason `owner_correction`); `by="correction"`; the triggering message id is appended to `evidence`.
- Origin gate: it must run only in a turn whose user message is `origin='owner'` and `quality='ok'`. Read `daemon/tools/policy.py` and `TurnContext` to find how a tool is restricted by origin; use that mechanism, do not invent a second one. Not a "needs approval" tool (owner preference: tools just run).
- Admin: `POST /admin/api/memory/{id}/status {status: "retired"|"expired"|"active"}` → `set_status(..., by="owner")`.

- [ ] **Step 1: Write failing tests** — `test_expire_removes_fact_from_next_injection`, `test_unknown_fact_id_is_a_tool_error`, `test_already_expired_is_reported_not_repeated`, `test_refused_from_proactive_origin`, `test_refused_from_untrusted_tool_output`, `test_refused_when_turn_row_is_ambient` (Review Focus 4 — all three assert the row is unchanged), `test_cannot_create_or_edit_body` (extra args ignored / schema rejects), `test_admin_restore_returns_fact`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement**; wire in `app.py`; close the reachable entries.
- [ ] **Step 4: Run** + suite — PASS.
- [ ] **Step 5: Commit** `memory: "그거 이제 아니야" takes effect in the same conversation`.

### Task 8: Entities — kinds, merge, eligibility (§5)

**Files:**
- Modify: `daemon/memory/entities.py`, `daemon/memory/store.py`, `daemon/reflection.py` (kind normalisation, skip entities sourced only from non-`ok` rows)
- Test: `tests/test_entities.py`, `tests/test_reflection.py`

**Interfaces:**
- Produces:
  - `ENTITY_KINDS: frozenset[str]` (the eight in Global Constraints); `normalize_kind(raw: str | None) -> str | None` (maps e.g. `"dog"`→`"pet"`, `"company"`→`"organization"`; unknown → `"topic"`).
  - `proactive_eligible(kind: str | None) -> bool` — False for `self`, `assistant`, `place`. (Read by part 2; only provided here.)
  - `Store.set_entity_kind(entity_id: int, kind: str) -> None`; `Store.merge_entities(loser_id: int, winner_id: int, *, now: datetime) -> None` (repoint links, `merged_into`, loser name into winner `aliases`); `Store.entities` excludes merged rows.
  - `EntityNotes.merge(loser: str, winner: str, *, now: datetime) -> None` — appends the loser's sections under the winner's note with a `## merged from {loser}` heading, file first, then mirror; loser file kept with a one-line pointer.

- [ ] **Step 1: Write failing tests** — `test_dog_kind_normalises_to_pet`, `test_merge_moves_sections_and_links` (`UJET.cx` into `UJET`), `test_merged_entity_not_listed`, `test_self_and_assistant_not_proactive_eligible`, `test_entity_only_in_ambient_rows_is_not_created`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** + suite — PASS.
- [ ] **Step 5: Commit** `memory: entities have real kinds, duplicates merge, and the owner is not a topic`.

### Task 9: Weekly consolidation + `USER.md` (§4, §7)

**Files:**
- Create: `daemon/memory/consolidation.py`
- Modify: `daemon/app.py` (schedule beside the persona cron, `day_of_week=PERSONA_DAY`, sharing `catchup_lock`), `daemon/admin/routes.py` + `static/index.html` (last run summary; `USER.md` at top of Memory tab), `tests/test_reachable.py`
- Test: `tests/test_consolidation.py`

**Interfaces:**
- Consumes: Task 3 store/curated methods, Task 5 evidence rules, Task 8 merge.
- Produces:
  - `Proposal(action: Literal["keep","confirm","retire","expire","merge","rekind"], fact_id: int, evidence: tuple[int, ...] = (), target_id: int | None = None, kind: str | None = None, section: Literal["기본 정보","일·커리어","관계","관심사","지금 진행 중"] | None = None, reason: str = "")`
  - `class Consolidation.__init__(self, data_dir: Path, store: Store, gateway: Gateway, curated: CuratedMemory, notes: EntityNotes)`; `async run(now: datetime) -> ConsolidationResult` with `ConsolidationResult(applied: list[Proposal], deferred: list[Proposal], rejected: list[tuple[Proposal, str]], artifact: Path)`.
  - `MAX_REMOVALS_PER_RUN = 5` (retire + expire + merge combined); over-cap proposals go to `deferred`, oldest-unconfirmed first applied.
  - One `Task.REFLECTION` call; input = every active fact (id, kind, body, last_confirmed_at, evidence snippets) + last 7 days of `ok` owner rows with `[#id]`.
  - `confirm` / `retire` / `merge` need evidence ids passing Task 5's checks; `expire` of a state needs either evidence or `last_confirmed_at` older than `STATE_STALE_DAYS = 45`.
  - Artifact `memory/consolidation/YYYY-MM-DD.md`; `render_profile(sections: dict[str, list[Row]]) -> str` written to `memory/USER.md` with a header saying it is generated and corrections go through the admin.

- [ ] **Step 1: Write failing tests** — `test_cap_defers_the_sixth_removal` (Review Focus 5), `test_retire_without_valid_evidence_is_rejected`, `test_expire_stale_state_without_evidence_allowed_after_45_days`, `test_merge_retires_duplicate_pointing_at_winner`, `test_malformed_reply_changes_nothing`, `test_user_md_groups_by_section_and_ages_states`, `test_artifact_lists_applied_deferred_rejected`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement**; wire the cron. **Step 4: Run** + suite — PASS.
- [ ] **Step 5: Commit** `memory: a weekly pass sees the whole sheet - expires, merges and confirms, announced and capped`.

### Task 10: One-time cleanup `daemon memory review` (§8)

**Files:**
- Create: `daemon/memory/review.py`
- Modify: CLI entry (grep `def reindex` / `"reindex"` in `daemon/cli.py` or equivalent), `tests/test_reachable.py`
- Test: `tests/test_memory_review.py`

**Interfaces:**
- Consumes: `label_backfill` (Task 2), `Consolidation` (Task 9), `normalize_kind`/`merge_entities` (Task 8), FTS search on `messages_fts` for evidence reconstruction.
- Produces: `async plan_review(data_dir: Path, store: Store, gateway: Gateway) -> ReviewPlan`; `ReviewPlan(labels: dict[str, int], facts: list[Proposal], entities: list[tuple[str, str]], unsupported: list[int])`; `format_plan(plan) -> str` (Korean, readable); `async apply_review(plan, data_dir, store, curated, notes) -> None` (`by="review"`). CLI: `daemon memory review` prints the plan and changes nothing; `--apply` applies the printed plan. The 5-per-run cap does **not** apply to the review (the owner reads the whole plan first) — state this in the docstring.
- Unsupported existing facts are *flagged* in the plan, never retired automatically.

- [ ] **Step 1: Write failing tests** — `test_dry_run_changes_nothing` (db + core.md byte-identical after), `test_apply_expires_past_flight_and_curates_out_event` (fixture mirroring #21 / #20), `test_unsupported_fact_is_flagged_not_retired`, `test_apply_merges_ujet_duplicates`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** + suite — PASS.
- [ ] **Step 5: Run against a `.backup` copy of the real data dir** (resident untouched; see memory note on live-QA'ing a worktree build: cwd shadows PYTHONPATH, `.env` is cwd-relative). Paste the dry-run plan into the PR, compare with the spec §8 expectations, and report every mismatch. Do not `--apply` to the real data — the owner does that after reading.
- [ ] **Step 6: Commit** `memory: a review that shows what the cleanup would change before it changes anything`.

---

## Final check (after Task 10)

- [ ] Run Task 0's eval before (on `origin/main`) and after (on the branch) against the same item file; report per-category numbers with run conditions.
- [ ] Update `docs/ARCHITECTURE.md` memory section and `daemon/CLAUDE.md` pointers for new files; `python3 scripts/check_docs.py`.
- [ ] One PR per task is fine; never merge without the owner's go-ahead.
