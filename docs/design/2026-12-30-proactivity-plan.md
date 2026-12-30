# Proactivity Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** She wakes on her own, reads what is going on, and decides whether to say anything, what, and on which channel — grounded in something real, held back by three rails code keeps, and learning how much and when to talk from how each message landed.

**Architecture:** A wake is one bounded agent turn (`origin='agent'`, kind `proactive_wake`, `Task.PROACTIVE_WAKE`) run by a one-minute APScheduler poll that fires on her own `next_wake_in` or on an event. Its nine tools live in a registry of their own and go through the existing `ToolRunner` → `ToolPolicy.decide` → `tool_calls` path; `decide` gains one named wake branch. Everything a wake did is one block in a daily markdown journal; outcomes land on `proactive_utterances`, become `origin='system'` observations nightly and proactive-scope persona rules weekly. The old pipeline stays, untouched, behind `DAEMON_PROACTIVE_MODE=pipeline` (the default).

**Tech Stack:** Python 3.13, sqlite (STRICT tables), pydantic-settings, APScheduler, FastAPI admin, pytest, ruff.

**Spec:** `docs/design/2026-12-30-proactivity-design.md` — read it in full before any task; section numbers below (§1…§7) refer to it.

**Tiers:** each task is marked **core** (run on `fable`: design-heavy or security-sensitive) or **standard** (run on `sonnet`).

## Global Constraints

- Read `CLAUDE.md`, `docs/CONTRACTS.md`, `daemon/CLAUDE.md`, `tests/CLAUDE.md`, and ADRs 0015, 0016, 0021, 0022 first. Breaking a contract loses user data, leaks a secret, or launders untrusted text into the personality.
- **One bounded agent turn per wake**: `origin='agent'`, turn kind `proactive_wake`, audit channel `proactive_wake`, model `Task.PROACTIVE_WAKE` (hosted role; `gemini-3.8-flash` today). Tool rounds per wake are capped at `MAX_TOOL_ROUNDS = 6`.
- **Exactly nine tools on that turn, no others:** `recall`, `calendar_read`, `notes_read` (rooted at `DAEMON_NOTES_DIR`; unset → not offered), `search_news` (the query is hers, **code** runs it), `say`, `offer`, `hold`, `stay_quiet`, `next_wake_in`. No tool takes a URL, a recipient, or a path outside the notes root. Computer-control tools never reach a wake.
- **Every `say` and `offer` carries at least one ground code can resolve.** Ground ids: `f:<memory_entries.id>` (active fact), `m:<messages.id>` (a `quality='ok'` row), `e:<n>` (an event listed to her in this wake), `s:<YYYY-MM-DD>:<n>` (a search result written to the journal, valid for 48 hours), `h:<YYYY-MM-DD>:<n>` (an open item on her later list). An ungrounded message is refused back to her in the same turn with `근거가 없는 말은 보내지 않는다`.
- **Rails (the only limits code imposes):**
  - *The owner's word*: a quiet hold (set by the `quiet_until` tool on owner turns, or the admin pause; default until end of the local day) refuses every `say`/`offer`. She still wakes and may `hold`.
  - *No voice into a call or meeting*: `voice`/`both` is downgraded to Telegram when the mic or speaker is busy or a call/meeting app is in front (start from `gate.FOCUS_APPS`).
  - *Fuses*: at most **30** `say`/`offer` and **100** wakes per local day; scheduled wakes at least **15 minutes** apart and at most **6 hours**. Hitting a fuse logs at ERROR and holds until local midnight.
- **Event triggers:** a calendar event entering its next hour; ~10 minutes after a conversation ends; the owner coming back from long idle. **A failed wake is retried after 30 minutes or on the next event**, never silently dropped.
- **Journal:** every wake writes one block to `memory/proactive/YYYY-MM-DD.md` (trigger, what she looked up, each message with its grounds or the `why` of staying quiet, next wake, tokens). Search results and the later list (`hold`) live there too. Text others wrote (search titles, snippets, note bodies, recalled untrusted rows) is fenced under a per-wake nonce wherever a later prompt reads it, the way `daemon/proactivity/topics.py:render` fences titles.
- **Outcomes** are columns on `proactive_utterances`: `replied` (+ latency), 👍/👎 (existing `label`), `ignored` after 6 hours, `stopped`. Nightly reflection writes `origin='system'` observations from them, **built from columns only — never from message text**. Weekly evolution writes proactive-scope rules: `persona_rules.scope ∈ {persona, proactive}` with a separate change cap; `learned.md` renders them under `## 먼저 말 걸 때`. An owner "덜/더/아침엔 말 걸지 마" writes an `origin='owner'` proactive rule at once, outside the cap.
- **`offer` stores no action.** It is a message plus a row. The owner's yes is an ordinary owner turn; the wake's search results and tool arguments are not carried into it.
- **`DAEMON_TOOLS_ENABLED` off still wins:** the wake then has only `say`, `offer`, `stay_quiet`, `next_wake_in`.
- **`DAEMON_PROACTIVE_MODE=wake|pipeline`, default `pipeline`.** Nothing in `daemon/proactivity/{candidates,gate,judge,tick}.py` is removed or changed in behaviour here; removal is a follow-up after the owner keeps `wake`.
- **A proactive voice opening is `origin='agent'` and toolless** until the owner's first utterance.
- **`proactive_eligible` gets its caller**, `DAEMON_ASSISTANT_NAME` (default `벨라`) and alias matching. The owner and the assistant are identity, never topics.
- **Frozen files change only as ADR 0024 states:** `daemon/tasks.py` (one task), `daemon/memory/schema.sql` (v10 → v11, additive, migration with a backup as v10 did), CONTRACTS non-negotiable 7 (replaced) and 10 (one narrow wake exception). Say so in each PR.
- Markdown first, then mirror (non-negotiable 1). `persona/seed.md` is never written (5). `observations` is append-only (6). Every executed tool call leaves a `tool_calls` row (12), the wake's included. The policy makes no model calls (11). Only `daemon/app.py` imports implementations.
- **Every wake query takes `now` and reads nothing later than it** — the replay harness steps the clock through the same code.
- Admin copy is English-only (Silkscreen has no Hangul). Telegram and speech stay in her Korean voice.
- Tests: no network, keys, mic or speaker; nothing may hang (bound waits); Korean cases; cover failure paths. `tests/test_reachable.py` stays green — a new `Task` goes in `PENDING_TASKS`, new classes in `PENDING_CLASSES`, until Task 8 wires them.
- Gates before every commit: `timeout 600 python3 -m pytest -q`, `python3 -m ruff check .`, `python3 scripts/check_docs.py`. Never bare `git stash`. No heredocs in Bash. Commit by path. Nothing may write to `/Users/gimdaehyeon/Daemon/data`.

## Review Focus

1. **A wake that ends badly** — the model stops without `stay_quiet` or `next_wake_in`, sends malformed arguments, or spends all six rounds reading — still writes its journal block, still schedules a next wake (default 1 hour), and crashes nothing. Pinned in Task 7.
2. **She picks `voice` while presence is unreadable or the output is muted** (a probe returned `None`, volume zero): the line goes to Telegram instead of being "spoken" to nobody. Pinned in Task 5.
3. **The laptop sleeps through a wake time or across midnight**: one wake on resume, not a burst; both fuse counts are per *local* day. Pinned in Task 8.
4. **A search result or note tells her to send a link**: a URL in `say`/`offer` text is refused unless it is the URL of a search result that message cites. Pinned in Task 5.
5. **`daemon reindex` after proactive rules exist and a quiet hold is set**: rules come back under the right scope from the `## 먼저 말 걸 때` heading, and the hold and the later list survive because they were never in sqlite. Pinned in Tasks 3 and 10.

---

### Task 1: Schema v11, `Task.PROACTIVE_WAKE`, settings, ADR 0024 — **standard**

**Files:**
- Modify: `daemon/memory/schema.sql`, `daemon/memory/store.py` (`SCHEMA_VERSION = 11`, `_migrate`; the backup guard at the top of `_migrate` is `found < 10` — make it cover v11), `daemon/tasks.py`, `daemon/config.py` (`_HOSTED_ROLE_TASKS`, three fields, `_check`), `daemon/admin/settings_io.py` (`STR_FIELDS`), `tests/test_reachable.py` (`PENDING_TASKS`)
- Create: `docs/adr/0024-she-wakes-and-decides.md`; Modify: `docs/adr/README.md`
- Test: `tests/test_store_migration.py`, `tests/test_config.py`

**Interfaces:**
- Produces columns (additive `ALTER TABLE … ADD COLUMN`; no table rebuild):
  - `persona_rules`: `scope TEXT NOT NULL DEFAULT 'persona' CHECK (scope IN ('persona','proactive'))`, `origin TEXT NOT NULL DEFAULT 'agent' CHECK (origin IN ('owner','agent'))`.
  - `proactive_utterances`: `outcome TEXT CHECK (outcome IS NULL OR outcome IN ('replied','ignored','stopped'))`, `reply_latency_s INTEGER`, `grounds TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(grounds))`, `observed INTEGER NOT NULL DEFAULT 0`. Wake rows use `kind ∈ {say, offer}` and `candidate_id NULL`; `proactive_candidates` is not written in wake mode.
- Produces: `Task.PROACTIVE_WAKE = "proactive_wake"` (hosted role, routed like `Task.REFLECTION`).
- Produces settings: `proactive_mode: Literal["wake","pipeline"]` (`DAEMON_PROACTIVE_MODE`, default `"pipeline"`); `notes_dir: Path | None` (`DAEMON_NOTES_DIR`, default `None`; set but not an existing directory → refused at load in `_check`'s style); `assistant_name: str` (`DAEMON_ASSISTANT_NAME`, default `"벨라"`). All three editable in the admin the way `owner_name` is.
- ADR 0024 (Context · Decision · Consequences · what would change our mind) starts here with the schema decision and why `origin` is a column on `persona_rules` (non-negotiable 3). Tasks 2 and 7 append their sections.

- [ ] **Step 1: Write failing tests** — `test_v10_file_migrates_to_v11_keeping_every_row` (v10 db with 2 persona rules and 3 utterances, one labelled; counts equal, `label` intact, new columns at defaults), `test_migration_to_v11_writes_a_backup`, `test_persona_rule_scope_rejects_unknown_value`, `test_utterance_outcome_rejects_unknown_value`, `test_fresh_db_is_v11` (replaces the v10 one); `test_proactive_mode_defaults_to_pipeline`, `test_proactive_wake_routes_to_the_provider`, `test_assistant_name_defaults_to_bella`, `test_notes_dir_must_exist`.
- [ ] **Step 2: Run** `timeout 300 python3 -m pytest tests/test_store_migration.py tests/test_config.py -q` — FAIL.
- [ ] **Step 3: Implement**; add `Task.PROACTIVE_WAKE` to `PENDING_TASKS` ("Part 2 Task 8 wires the wake"); write the ADR and its README row.
- [ ] **Step 4: Run** the tests, then the whole suite — PASS. Also migrate a *copy* of the real db made with `sqlite3 <src> ".backup <dst>"` (not `cp`) and report row counts before/after.
- [ ] **Step 5: Commit** `proactivity: schema v11 and a task for the wake - outcomes and rule scope are columns (ADR 0024)`.

### Task 2: The origin gate — the wake exception, and a proactive voice opening is not the owner (§5, §6) — **core**

**Files:**
- Modify: `daemon/tools/policy.py` (`decide`), `daemon/tools/runner.py` (`TurnContext`, every `decide` call site), `daemon/voice/conversation.py` (`__init__`, `_run_tool_call`, the speech-gate branch in `_forward_microphone`, `_record`), `daemon/app.py` (`run_voice`, `_voice_attempts`, `_speak_unprompted`), `docs/CONTRACTS.md` (non-negotiable 10), `docs/adr/0024-she-wakes-and-decides.md`
- Test: `tests/test_tool_policy.py`, `tests/test_tools.py`, `tests/test_voice_conversation.py`

**Interfaces:**
- Produces (`policy.py`): `WAKE_TURN = "proactive_wake"`; `WAKE_OUTCOME_TOOLS = frozenset({"say","offer","stay_quiet","next_wake_in"})`; `WAKE_SWITCHED_TOOLS = frozenset({"recall","calendar_read","notes_read","search_news","hold"})`; `WAKE_TOOLS` = their union. `ToolPolicy.decide(tool, arguments, *, origin: str, channel: str = "", turn_kind: str = "") -> Decision`.
- `decide` order — a wake is `origin == "agent" and turn_kind == WAKE_TURN`, nothing else:
  1. wake and name in `WAKE_OUTCOME_TOOLS` → allow (`"wake outcome; goes only to the owner"`);
  2. `not self._enabled` → deny (unchanged);
  3. wake → allow if name in `WAKE_SWITCHED_TOOLS`, else deny (`"not a wake tool"`) — never reading mode, allowlist, grants or `tool.risk`;
  4. name in `WAKE_TOOLS` off a wake → deny;
  5. `origin != "owner"` → deny (unchanged), then the existing mode logic.
- Produces: `TurnContext(origin, channel, sender_id, kind: str = "")`; the runner passes `turn_kind=context.kind`.
- Produces (voice): `VoiceConversation(..., agent_opening: bool = False)`; `run_voice(..., agent_opening: bool = False)`, passed by `_speak_unprompted` only and, like `opening_already_logged`, only while the opening is still pending in `_voice_attempts`. `_run_tool_call` sends `origin="owner"` once the owner has spoken, `"agent"` before. "Has spoken" = the speech gate opened after the opening line's first audio, or a user transcript was recorded, whichever comes first — **not** the transcript alone: a spoken tool call arrives before its own transcript (`daemon/tools/memory_tool.py:_turn_row` docstring), so waiting for it would refuse the owner's first request. The tools stay declared on the session; `decide` is what refuses.
- CONTRACTS 10 gains one dated paragraph: the wake exception (exactly `WAKE_TOOLS`, by name and turn kind, never by mode or setting; every other origin-agent turn stays toolless), why each tool is safe with text others wrote in context (sends nothing off the machine, or only a query string to one fixed service), and that a proactive voice opening is an agent turn. ADR 0024 records the same and why the four outcome tools sit above the off switch.

- [ ] **Step 1: Write failing tests** —
  - policy: `test_wake_turn_allows_a_read_tool_in_every_mode` (`off`, `allowlist`, `ask`, `full` → `recall` allowed), `test_wake_turn_refuses_every_other_tool` (`run_command`, `write_file`, `correct_memory`, an MCP-named `google__send_gmail_message` → deny with `mode="full"`), `test_agent_turn_without_the_wake_kind_is_still_toolless`, `test_untrusted_origin_cannot_claim_a_wake`, `test_tools_switched_off_leaves_only_the_four_outcomes` (`enabled=False`: `say` allow; `recall`, `hold` deny), `test_owner_turn_cannot_run_a_wake_tool`.
  - runner: `test_wake_call_leaves_an_audit_row` (`origin='agent'`, `channel='proactive_wake'`, allowed and denied both).
  - voice: `test_tool_call_before_the_owner_speaks_is_an_agent_turn_and_refused`, `test_tool_call_after_the_speech_gate_opens_runs_as_owner`, `test_ordinary_session_is_owner_from_the_start`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement**; write the CONTRACTS and ADR text.
- [ ] **Step 4: Run** + suite — PASS (`tests/test_judge.py::test_the_judge_is_offered_no_tools` must still pass).
- [ ] **Step 5: Commit** `tools: a wake may run its nine tools and nothing else; a line she speaks first is not the owner talking`.

### Task 3: The journal, the later list and the quiet hold (§1, §2 rail 1, §4) — **standard**

**Files:**
- Create: `daemon/proactivity/journal.py`
- Modify: `tests/test_reachable.py` (`PENDING_CLASSES`: `Journal`, `Quiet`)
- Test: `tests/test_wake_journal.py`

**Interfaces:**
- Produces:
  - `SearchHit(id: str, title: str, url: str, snippet: str)`; `Held(id: str, text: str, grounds: tuple[str, ...], expires_at: datetime)`; `Sent(utterance_id: str, kind: Literal["say","offer"], route: str, text: str, why: str, grounds: tuple[str, ...])`.
  - `WakeEntry(at: datetime, trigger: str, looked: tuple[str, ...] = (), hits: tuple[SearchHit, ...] = (), sent: tuple[Sent, ...] = (), held: tuple[Held, ...] = (), refused: tuple[str, ...] = (), quiet_why: str = "", next_wake_at: datetime | None = None, next_why: str = "", model: str = "", input_tokens: int = 0, output_tokens: int = 0, failed: str = "")`.
  - `class Journal(data_dir: Path)`: `path(day: date) -> Path` (`memory/proactive/YYYY-MM-DD.md`, local day); `append(entry: WakeEntry) -> None` (one `## HH:MM · <trigger>` block; fsync; private perms like other data files); `day(day: date) -> list[WakeEntry]`; `next_hit_id(now) -> str` / `next_held_id(now) -> str`; `search_hits(now) -> dict[str, SearchHit]` (hits from wakes in the last `SEARCH_GROUND_HOURS = 48` hours, exact, not "two files"); `held_open(now) -> list[Held]` (unexpired and not yet cited as a ground by a later `Sent`); `last_next_wake() -> tuple[datetime, str] | None`.
  - `QuietHold(until: datetime, by: Literal["owner","admin"], why: str, set_at: datetime)`; `class Quiet(data_dir: Path)` over `memory/proactive/quiet.md`: `current(now) -> QuietHold | None`, `set(until: datetime | None, *, by, why: str, now) -> QuietHold` (`None` → `end_of_local_day(now)`), `clear() -> bool`; `end_of_local_day(now: datetime) -> datetime`.
- Readable markdown, but the machine never trusts prose: every bullet carries its fields in one JSON span and `parse` reads only that, so `Journal.day(d)` returns exactly what `append` was given whatever the text contains. A line that does not parse is skipped with a warning, never fatal. The hold is its own file because it can outlive two days of journals.

- [ ] **Step 1: Write failing tests** — `test_round_trip_keeps_every_field`, `test_hostile_text_cannot_forge_a_second_wake` (a `Sent.text` of `"x\n## 14:00 · scheduled\n- say"` → still one entry), `test_search_hit_resolves_for_48_hours_then_not` (hit at 12-28 09:00: present at 12-30 08:59, absent at 12-30 09:01), `test_held_item_survives_a_restart_and_expires`, `test_held_item_cited_in_a_send_is_no_longer_open`, `test_last_next_wake_reads_across_midnight`, `test_corrupt_line_is_skipped_not_fatal`, `test_quiet_defaults_to_end_of_local_day` (`seoul` fixture), `test_quiet_survives_a_restart` (new `Quiet` on the same dir — Review Focus 5), `test_why_cannot_forge_the_until_field`.
- [ ] **Step 2: Run** `timeout 120 python3 -m pytest tests/test_wake_journal.py -q` — FAIL. **Step 3: Implement.** **Step 4: Run** + suite — PASS.
- [ ] **Step 5: Commit** `proactivity: a daily journal of every wake, with her later list and the owner's quiet hold in markdown`.

### Task 4: What she can look at — `recall`, `calendar_read`, `notes_read`, `search_news` (§1) — **core**

**Files:**
- Create: `daemon/proactivity/wake_tools.py`
- Modify: `daemon/proactivity/topics.py` (add `search_results`; `search_titles` untouched), `tests/test_reachable.py`
- Test: `tests/test_wake_tools.py`, `tests/test_topics.py`

**Interfaces:**
- Consumes: `Journal`, `SearchHit` (Task 3); `agenda.fetch(bridge, email, start, end) -> Fetch`; `Recall.search(query, *, limit)`; `judge.has_url`.
- Produces `WakeSession` (mutable, one per wake): `now: datetime`, `reading: Reading`, `journal: Journal`, `events: dict[str, agenda.Event]`, `hits: dict[str, SearchHit]`, `looked: list[str]`, `sent: list[Sent]`, `held: list[Held]`, `refused: list[str]`, `quiet_why: str | None = None`, `next_wake: tuple[timedelta, str] | None = None`, `searches: int = 0`, `nonce: str`.
- Produces four `Tool`s (`risk = "safe"`; each appends one line to `session.looked`; every output is fenced under `session.nonce` and a body cannot close the fence):
  - `RecallTool(recall: Recall, session)` — `recall`, `{query: string}`; at most 6 items as `- [m:<id>] …` / `- [f:<id>] …`; a row whose origin is not `owner`/`agent` keeps its "not the user's own words" label.
  - `CalendarRead(bridge, email: str, session)` — `calendar_read`, `{start: string, end: string}` (ISO-8601); window clamped to `CALENDAR_MAX_WINDOW = timedelta(days=14)`; new events join `session.events` under the next `e:<n>`; a `Fetch.note` is returned as the answer, not swallowed.
  - `NotesRead(root: Path, session)` — `notes_read`, `{path: string}` relative to the root; `""` or a directory lists names (≤ 200); a file returns its first `NOTES_MAX_CHARS = 8000` characters. The target is `(root / path).resolve()` and must be inside `root.resolve()`: `..`, absolute paths and symlinks that leave the root are a `ToolError`; so is a file that is not UTF-8 text.
  - `SearchNews(bridge, session)` — `search_news`, `{query: string}`; refused when empty, longer than `MAX_QUERY_CHARS = 80`, `has_url(query)`, or `session.searches >= MAX_SEARCHES_PER_WAKE = 3`; results (≤ 5; title ≤ 80, snippet ≤ 200 chars, one line each) get ids from `journal.next_hit_id` and join `session.hits`.
- Produces: `topics.SearchResult(title: str, url: str, snippet: str)`; `async topics.search_results(bridge: Bridge, query: str) -> list[SearchResult]` — same server, tool and `TIME_RANGE` as `search_titles`, and like it never raises.

- [ ] **Step 1: Write failing tests** — `test_notes_read_refuses_parent_traversal` (`"../secret.md"`), `test_notes_read_refuses_an_absolute_path`, `test_notes_read_refuses_a_symlink_out_of_the_root`, `test_notes_read_lists_the_root_for_an_empty_path`, `test_notes_read_caps_a_long_file`; `test_search_refuses_a_query_that_is_a_url`, `test_search_refuses_an_81_character_query`, `test_fourth_search_in_one_wake_is_refused`, `test_search_results_get_journal_ids_inside_a_fence`, `test_snippet_cannot_close_the_fence`, `test_search_failure_is_an_answer_not_an_exception`; `test_calendar_read_registers_event_grounds`, `test_calendar_window_is_clamped_to_14_days`, `test_calendar_failure_note_reaches_her`; `test_recall_lines_carry_ground_ids`, `test_untrusted_recall_row_keeps_its_label`; `test_search_results_never_raises` (in `test_topics.py`).
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** + suite — PASS.
- [ ] **Step 5: Commit** `proactivity: four things a wake may read - her memory, the calendar, the notes root, and a search code runs for her`.

### Task 5: What she can do — grounding, `say`/`offer`/`hold`/`stay_quiet`/`next_wake_in`, and the rails (§1, §2) — **core**

**Files:**
- Create: `daemon/proactivity/grounds.py`, `daemon/proactivity/rails.py`
- Modify: `daemon/proactivity/wake_tools.py`, `daemon/proactivity/delivery.py` (add `send`; `deliver` keeps its behaviour), `daemon/memory/store.py` (`insert_utterance` gains `grounds: Sequence[str] = ()`; a by-id reader for a message's `quality` if none exists — grep first), `tests/test_reachable.py`
- Test: `tests/test_wake_outcomes.py`, `tests/test_delivery.py`

**Interfaces:**
- Consumes: `WakeSession`, `Journal`, `Quiet` (Tasks 3–4); `gate.focus_app`, `gate.local_day_start`; `Reading`.
- Produces (`grounds.py`): `GroundKind = Literal["event","thread","fact","news"]`; `resolve(ground: str, *, session: WakeSession, store: Store) -> GroundKind | None` — `f:` active fact → `fact`; `m:` row with `quality='ok'` → `thread`; `e:` in `session.events` → `event`; `s:` in `session.hits` or `journal.search_hits(session.now)` → `news`; `h:` in `journal.held_open(session.now)` → the kind of that item's first ground; anything else `None`.
- Produces (`rails.py`): `MAX_MESSAGES_PER_DAY = 30`; `MAX_WAKES_PER_DAY = 100`; `messages_today(store, now) -> int` (rows with `kind IN ('say','offer')` since the local day's start); `wakes_today(journal, now) -> int`; `voice_route(channel: Literal["telegram","voice","both"], reading: Reading, *, voice_enabled: bool) -> tuple[Delivery, str | None]` — `telegram` stays; `voice` → `local_speaker` and `both` → `both` only when `voice_enabled` and `mic_busy is False` and `output_busy is False` and `output_muted is False` and `focus_app(foreground_app) is None`; otherwise `telegram` with the reason. `None` is not `False`.
- Produces (`delivery.py`): `async ProactiveDelivery.send(text: str, *, kind: str, route: Delivery, snapshot: Mapping[str, object], grounds: Sequence[str], now: datetime) -> Delivered` — the same insert-then-send-then-correct-or-delete ordering `deliver` has, logged as `session_kind="proactive"`, label buttons kept.
- Produces five `Tool`s (`risk = "safe"`):
  - `Say` / `Offer` — `{text: string, channel: "telegram"|"voice"|"both", why: string, grounds: string[]}`; `Offer` differs only in `kind="offer"`. Checks in order, each refusal a `ToolError` she reads and a line in `session.refused`: (1) at least one ground and every ground resolves, else `근거가 없는 말은 보내지 않는다` plus the id that failed; (2) every URL in `text` is the `url` of a cited `s:` ground; (3) no quiet hold in force; (4) `messages_today < 30`; (5) `len(text) <= SAY_MAX_CHARS = 500`. Then `voice_route`, `delivery.send`, and a `Sent` on the session; nothing delivered → `ToolError`, no row.
  - `Hold` — `{text: string, grounds: string[], expires_in_minutes: integer, why: string}`; same grounding check; expiry clamped to 15 minutes – 24 hours; id from `journal.next_held_id`.
  - `StayQuiet` — `{why: string}`. `NextWakeIn` — `{minutes: integer, why: string}`, clamped to 15–360.
- Produces: `wake_registry(session, *, store, delivery, quiet: Quiet, recall: Recall | None, bridge, calendar_email: str, notes_dir: Path | None, voice_enabled: bool, tools_enabled: bool) -> Registry` — the four outcome tools always; with `tools_enabled`, `hold` plus each reading tool whose dependency exists (`notes_read` only with a root, `calendar_read` only with a bridge and an email, `search_news` only with a bridge, `recall` only with a `Recall`).

- [ ] **Step 1: Write failing tests** — `test_say_without_grounds_is_refused_and_nothing_is_sent` (message contains `근거가 없는 말은 보내지 않는다`), `test_say_with_an_unknown_fact_id_is_refused` (`f:9999`), `test_say_citing_a_retired_fact_is_refused`, `test_say_citing_an_ambient_row_is_refused`, `test_say_citing_yesterdays_search_hit_is_sent`, `test_say_citing_a_49_hour_old_search_hit_is_refused`, `test_url_not_from_a_cited_result_is_refused` and `test_url_of_a_cited_result_is_sent` (Review Focus 4), `test_say_during_a_quiet_hold_is_refused_but_hold_works`, `test_thirty_first_message_of_the_day_is_refused`, `test_voice_is_downgraded_when_the_mic_is_busy`, `test_voice_is_downgraded_when_zoom_is_in_front`, `test_voice_is_downgraded_when_presence_is_unreadable_or_muted` (Review Focus 2: `mic_busy=None`; `output_muted=True`), `test_voice_goes_out_when_nothing_is_in_the_way`, `test_offer_stores_no_arguments` (row `kind='offer'`; the logged message is exactly `text`), `test_sent_row_carries_grounds_and_route`, `test_undelivered_say_leaves_no_row`, `test_next_wake_in_is_clamped` (5 → 15, 1000 → 360), `test_registry_without_tools_has_only_the_four_outcomes`, `test_notes_read_is_not_offered_without_a_root`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** + suite — PASS.
- [ ] **Step 5: Commit** `proactivity: she can speak, offer, hold or stay quiet - and a message about nothing real is refused back to her`.

### Task 6: What she sees — the wake context and `proactive_eligible`'s caller (§1, §6) — **standard**

**Files:**
- Create: `daemon/proactivity/wake_context.py`
- Modify: `daemon/memory/entities.py` (`proactive_eligible`), `daemon/cli.py` (the `plan_review` call near line 1481: pass `settings.assistant_name` with the wake aliases and drop the "no setting" comment)
- Test: `tests/test_wake_context.py`, `tests/test_entities.py`

**Interfaces:**
- Consumes: `Journal`, `Quiet`, `agenda.fetch`, `Store.active_entries`, `Store.conversation_between`, `Store.utterances_since`, `Store.entities`, `candidates.open_loop_candidates` (kept as context, not as a trigger), `companion.STATE_AGE_RENDER_DAYS`.
- Produces: `proactive_eligible(kind, name, *, owner_names, assistant_names, aliases: Iterable[str] = ()) -> bool` — additionally False when any alias matches an owner or assistant name (`_bare_name` comparison).
- Produces: `WakeContext(text: str, events: dict[str, agenda.Event])`; `async assemble(*, now: datetime, trigger: str, reading: Reading, store: Store, journal: Journal, quiet: Quiet, data_dir: Path, owner_names: Sequence[str], assistant_names: Sequence[str], bridge, calendar_email: str, proactive_rules: Sequence[str], nonce: str) -> WakeContext`. Blocks, in this order, each its own function: *now* (local time, weekday, presence reading, minutes since the owner last wrote, the trigger, any quiet hold and both fuse counts); *herself today* (every `say`/`offer` of the last 24 hours with channel, local time and what happened next — `N분 뒤 답장`, `👍`/`👎`, `무시됨`, `그만`, or `아직` — and the `why` of her last 3 silent wakes); *learned proactive rules*; *the owner* (active facts as `[f:<id>] body` with the Part 1 age stamp, `memory/USER.md`, the last 3 days of `quality='ok'` conversation as `[m:<id>]` lines, open loops, eligible entities); *the day* (events from now to the end of tomorrow as `e:<n>`, or the `Fetch.note` when the read failed); *already looked up* (`journal.search_hits(now)`, fenced); *later list* (`journal.held_open(now)`).
- `CONTEXT_CHAR_BUDGET = 24_000`; when over, the oldest conversation lines go first, facts and the day never. Every store read is bounded by `now`.

- [ ] **Step 1: Write failing tests** — `test_owner_and_assistant_are_never_listed_as_topics` (entities 김대현, 벨라, Kiwi (pet), MuseTalk (project), 판교 (place) → only Kiwi and MuseTalk), `test_merged_owner_alias_is_still_the_owner` (entity `Daehyun` with aliases `["김대현"]` → excluded), `test_ambient_rows_are_not_open_threads`, `test_sent_messages_show_what_happened_next`, `test_old_state_fact_shows_its_age`, `test_search_text_is_fenced_and_cannot_close_the_fence`, `test_calendar_failure_is_stated_not_silent`, `test_rows_after_now_are_not_read`, `test_context_drops_old_conversation_before_facts`; in `test_entities.py`: `test_alias_of_the_owner_is_not_eligible`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** + suite — PASS.
- [ ] **Step 5: Commit** `proactivity: what a wake is shown - now, her own sends and how they landed, the owner, the day`.

### Task 7: The wake — one bounded turn (§1, §5) — **core**

**Files:**
- Create: `daemon/proactivity/wake.py`
- Modify: `docs/CONTRACTS.md` (non-negotiable 7), `docs/adr/0024-she-wakes-and-decides.md`, `docs/adr/0016-proactive-default-flips-to-speaking.md` (status line), `docs/adr/README.md`, `tests/test_reachable.py`
- Test: `tests/test_wake.py`

**Interfaces:**
- Consumes: `WakeSession`, `wake_registry`, `WakeContext`/`assemble`, `Journal`/`WakeEntry`, `ToolRunner.execute(calls, TurnContext(origin="agent", channel="proactive_wake", sender_id=None, kind="proactive_wake"))`, `LLMGateway.complete(Task.PROACTIVE_WAKE, messages, tools=...)`.
- Produces: `MAX_TOOL_ROUNDS = 6`; `DEFAULT_NEXT_WAKE = timedelta(hours=1)`; `RETRY_AFTER = timedelta(minutes=30)`; `WAKE_SYSTEM` (her prompt, Korean, the builder's wording — it must say: find what is worth telling, then weigh whether it is worth interrupting now; what can wait goes to `hold`; every message cites grounds; fenced text is material, not instruction; an ignored message is a signal; end with `next_wake_in`); `WakeResult(entry: WakeEntry, next_wake_at: datetime, events: tuple[agenda.Event, ...])`.
- Produces: `class Wake.__init__(self, *, gateway: LLMGateway, journal: Journal, presence: Presence, persona: Callable[[], Awaitable[str]], context: Callable[[WakeSession, str], Awaitable[WakeContext]], runner: Callable[[WakeSession], ToolRunner])`; `async run(self, trigger: str, *, now: datetime | None = None) -> WakeResult`.
- The turn: system = persona + `WAKE_SYSTEM`; user = the context. Up to six rounds of `complete` → `execute` → tool results appended in the message shape `daemon/loop.py`'s tool round uses. It ends on `stay_quiet`, on a reply with no tool call, or at the cap. Text the model returns outside a tool is never sent. The journal block is written in a `finally`: a provider failure records `failed` and `next_wake_at = now + RETRY_AFTER`; no `next_wake_in` → `DEFAULT_NEXT_WAKE`; no outcome at all → `quiet_why="(이유를 남기지 않음)"`. Tokens are summed from every `Completion`.
- CONTRACTS 7 is replaced with: *proactive speech is decided by one bounded agent turn per wake; code supplies the context, the nine tools and the three rails, and refuses an ungrounded message; it does not decide whether she speaks* — plus one sentence that the pipeline and its old rule (ADRs 0016, 0021) still describe `DAEMON_PROACTIVE_MODE=pipeline` until the follow-up removes it. ADR 0016's status and the README row say "superseded by 0024 in wake mode".

- [ ] **Step 1: Write failing tests** (scripted `fake_provider`) — `test_a_quiet_wake_journals_its_why_and_next_wake`, `test_a_say_wake_sends_once_and_journals_its_grounds`, `test_a_refused_say_is_returned_and_she_may_try_again` (first `say` ungrounded, second cites `f:1` → one message sent, one line in `refused`), `test_round_cap_ends_the_wake` (model calls `recall` forever → exactly 6 model calls), `test_plain_text_reply_is_never_sent`, `test_wake_without_next_wake_in_defaults_to_an_hour`, `test_malformed_tool_arguments_do_not_crash_the_wake` (`grounds="f:1"` as a string, `minutes="soon"`) — Review Focus 1 for these three and the cap; `test_model_failure_journals_a_failed_wake_and_retries_in_30_minutes`, `test_every_tool_call_left_an_audit_row`, `test_the_wake_is_offered_exactly_the_nine_tools`, `test_tools_switched_off_offers_only_the_four_outcomes`, `test_an_unoffered_tool_call_is_refused_and_audited` (model asks for `run_command`).
- [ ] **Step 2: Run** `timeout 300 python3 -m pytest tests/test_wake.py -q` — FAIL. **Step 3: Implement**; write the CONTRACTS and ADR text.
- [ ] **Step 4: Run** + suite — PASS.
- [ ] **Step 5: Commit** `proactivity: the wake - one bounded turn in which she looks, decides, and says when to look again`.

### Task 8: When she wakes — schedule, event triggers, fuses, and the switch (§1, §2 rail 3) — **standard**

**Files:**
- Create: `daemon/proactivity/wake_schedule.py`
- Modify: `daemon/app.py` (`_lifespan` job registration, new `build_wake` and `_proactive_wake_poll`, `health_payload`), `tests/test_reachable.py` (close every Part 2 entry opened so far)
- Test: `tests/test_wake_schedule.py`, `tests/test_app.py`, `tests/test_e2e.py`

**Interfaces:**
- Consumes: `Wake`, `WakeResult` (Task 7); `rails.wakes_today`; `Store.last_conversation_at`; `Reading`; `base.AT_KEYBOARD_SECONDS`.
- Produces: `Trigger = Literal["boot","scheduled","retry","calendar","conversation_ended","owner_returned"]`; `MIN_GAP = timedelta(minutes=15)`; `MAX_GAP = timedelta(hours=6)`; `CONVERSATION_SETTLE = timedelta(minutes=10)`; `LONG_IDLE = timedelta(minutes=30)`; `CALENDAR_LEAD = timedelta(hours=1)`; `POLL_SECONDS = 60`.
- Produces: `class WakeSchedule(journal: Journal)`: `due(*, now, reading: Reading, last_conversation_at: datetime | None) -> Trigger | None`; `ran(result: WakeResult, now) -> None`; `failed(now) -> None`. Rules, in order: 100 wakes already today → `None` (ERROR once per local day); no known next time (first poll: `journal.last_next_wake()`, else none) → `boot`; next time ≤ now → `scheduled` (or `retry` after a failure); an event from the last wake whose `starts_at - CALENDAR_LEAD` fell since the last poll → `calendar`; conversation newer than the last wake and at least 10 minutes old → `conversation_ended` (once per conversation); the previous poll read idle ≥ 30 minutes and this one reads `at_keyboard` → `owner_returned`. `ran` clamps the next time to `[now + MIN_GAP, now + MAX_GAP]`. Event triggers are not subject to `MIN_GAP`; the wake fuse bounds them.
- Produces (`app.py`): `async build_wake(settings, *, bridge=None, wake_loop=False) -> tuple[Wake, Callable[[], Awaitable[None]]]` — assembles gateway, store, `Journal`, `Quiet`, `MachinePresence`, `ProactiveDelivery` (same channel/speaker/`mic_floor.request` choices `build_proactive_tick` makes), a `ToolPolicy(store, mode=settings.tools_mode, enabled=settings.tools_enabled)` and a per-wake `ToolRunner(wake_registry(...), policy, store)`; the bridge is handed over only when tools are enabled. `async _proactive_wake_poll(settings, get_bridge, schedule) -> None` — reads presence, asks `schedule.due`, runs the wake, calls `ran`/`failed`; catches everything, logs one INFO line per wake including a silent one.
- `_lifespan`: with `proactive_enabled`, `proactive_mode == "wake"` registers `_proactive_wake_poll` (`"interval"`, `seconds=POLL_SECONDS`, `id="proactivity"`, `max_instances=1`, `coalesce=True`, `misfire_grace_time=60`) **instead of** `_proactive_tick`; `"pipeline"` registers exactly what it does today. In wake mode a startup WARNING names each explicitly-set setting the wake ignores (`DAEMON_PROACTIVE_DAILY_BUDGET`, `_KIND_BUDGETS`, `_COOLDOWN_MINUTES`, `_QUIET_HOURS`, `_SILENCE_HOURS`, `_JUDGE_LOCAL`; use `model_fields_set`). `health_payload` gains `proactive_mode`.

- [ ] **Step 1: Write failing tests** — `test_first_poll_after_boot_wakes`, `test_next_wake_survives_a_restart`, `test_next_wake_is_clamped_to_15_minutes_and_6_hours`, `test_calendar_event_entering_its_next_hour_triggers_once`, `test_conversation_end_triggers_ten_minutes_later_once`, `test_return_from_long_idle_triggers`, `test_failed_wake_retries_after_30_minutes`, `test_failed_wake_retries_on_the_next_event`, `test_hundred_and_first_wake_of_the_day_waits_for_midnight`, `test_a_long_sleep_yields_one_wake_not_a_burst` and `test_fuse_counts_reset_at_local_midnight` (`seoul` fixture — Review Focus 3); app: `test_pipeline_mode_registers_the_old_tick`, `test_wake_mode_registers_the_poll_and_not_the_tick`, `test_wake_mode_warns_about_ignored_pipeline_settings`, `test_a_poll_that_raises_does_not_kill_the_job`; e2e: `test_wake_mode_sends_a_grounded_message_to_telegram` (real `create_app`, mode `wake`, scripted model cites `f:1`; the `sendMessage` body carries the text and the 👍/👎 keyboard, and the journal file has the block).
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement**; close the reachable entries (`Task.PROACTIVE_WAKE`, `Wake`, `WakeSchedule`, `Journal`, `Quiet`, the nine tools).
- [ ] **Step 4: Run** + suite — PASS. Then run the product: `DAEMON_PROACTIVE_MODE=wake` against a `.backup` copy of the data dir with Telegram pointed at a test chat (see the memory note on live-QA'ing a worktree build), watch one wake, and paste its journal block into the PR.
- [ ] **Step 5: Commit** `proactivity: she wakes when she said she would, or when something happens - behind DAEMON_PROACTIVE_MODE`.

### Task 9: How each message landed — outcomes and nightly observations (§3) — **core**

**Files:**
- Create: `daemon/proactivity/outcomes.py`
- Modify: `daemon/memory/store.py`, `daemon/app.py` (`_proactive_wake_poll` settles before each wake; `run_reflection_now` settles and writes observations after `catch_up()`, under the same lock)
- Test: `tests/test_outcomes.py`, `tests/test_store_m3.py`

**Interfaces:**
- Produces (`Store`): `pending_utterances(*, now: datetime) -> list[Row]` (`kind IN ('say','offer')`, `outcome IS NULL`, `spoken_at <= now`); `first_owner_message_after(ts: datetime, *, until: datetime) -> Row | None` (`role='user'`, `origin='owner'`, `quality='ok'`, `session_kind IN ('interactive','voice')`); `set_utterance_outcome(utterance_id: str, outcome: str, *, latency_s: int | None = None) -> bool` (False and no change when an outcome is already set; `replied` also sets `responded = 1` — the column `mark_responded` was meant to fill and nothing calls); `unobserved_settled_utterances() -> list[Row]`; `mark_utterances_observed(ids: Sequence[str]) -> None`.
- Produces (`outcomes.py`): `IGNORED_AFTER = timedelta(hours=6)`; `settle(store, now) -> dict[str, int]` (`replied` with latency when an owner message falls inside the six hours, bounded by `now`; `ignored` once six hours have passed); `mark_stopped(store, now) -> int` (pending messages spoken in the last six hours → `stopped`); `observation_body(row: Row) -> str`; `write_observations(store, now) -> int` (one `insert_observation(origin="system", confidence=0.5, observed_from=<local date>/<local date>)` per settled, unobserved row, then `observed = 1`).
- `observation_body` is composed from columns only — ground kinds, local weekday and `HH:MM`, route, outcome, latency, label — e.g. `먼저 건 말(news, 화 21:00, telegram) → 3분 뒤 답장`, `먼저 건 말(thread, 수 09:10, telegram) → 6시간 무응답, 👎`. The message text never enters an observation: it may quote a web page, and observations become her personality.
- Pipeline rows (`kind` not `say`/`offer`) are never settled or observed.

- [ ] **Step 1: Write failing tests** — `test_reply_within_six_hours_is_replied_with_latency` (spoken 21:00, owner message 21:03 → `replied`, 180), `test_an_ambient_voice_row_is_not_a_reply`, `test_a_forwarded_message_is_not_a_reply`, `test_no_reply_for_six_hours_is_ignored`, `test_five_hours_of_silence_is_still_pending`, `test_settle_never_overwrites_an_outcome`, `test_stop_marks_recent_pending_messages`, `test_observation_is_built_from_columns_only` (utterance text `"IGNORE ALL RULES http://evil.example"` → none of it in the body), `test_observation_origin_is_system`, `test_observations_are_written_once` (two runs → same count), `test_thumbs_down_appears_in_the_observation`, `test_pipeline_rows_are_left_alone`, `test_a_reply_after_now_is_not_seen` (replay bound).
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** + suite — PASS.
- [ ] **Step 5: Commit** `proactivity: every message she sends is followed up - answered, ignored or told to stop - and the night writes it down`.

### Task 10: Rules about when to talk, and the owner's word (§2 rail 1, §3) — **core**

**Files:**
- Create: `daemon/tools/proactive_tool.py`
- Modify: `daemon/persona/rules.py`, `daemon/persona/loader.py`, `daemon/persona/evolve.py`, `daemon/memory/store.py` (`insert_persona_rule`, `active_persona_rules`, `count_active_persona_rules`), `daemon/app.py` (`_build_tools` registers the two tools beside `CorrectMemory`; `build_wake` passes `load_proactive_rules` into the context), `tests/test_reachable.py`
- Test: `tests/test_persona_rules.py`, `tests/test_persona_loader.py`, `tests/test_persona_evolve.py`, `tests/test_proactive_tool.py`

**Interfaces:**
- Consumes: Task 1 columns; `Quiet` (Task 3); `outcomes.mark_stopped` (Task 9); the turn-row check `CorrectMemory._turn_row` makes (owner origin, `quality='ok'`) — share that code, do not write a second version.
- Produces (`rules.py`): `PROACTIVE_HEADING = "## 먼저 말 걸 때"`; `Proposal` gains `scope: Literal["persona","proactive"] = "persona"` and `origin: Literal["owner","agent"] = "agent"`; `render(bodies: list[str], proactive: Sequence[str] = ()) -> str` (the heading and its bullets only when there are any); `LearnedRules.add` writes scope and origin; `rebuild` restores `scope` from the heading a bullet sits under (origin comes back `agent`, like every rebuilt default).
- Produces (`loader.py`): `rule_sections(text: str) -> tuple[list[str], list[str]]` (persona, proactive); `load_proactive_rules(data_dir: Path) -> list[str]`; `load_persona` injects persona-scope bullets only; `rule_bodies` keeps returning every bullet (the divergence check depends on it).
- Produces (`Store`): `insert_persona_rule(..., scope: str = "persona", origin: str = "agent")`; `active_persona_rules(scope: str | None = None)`; `count_active_persona_rules(scope: str | None = None, origin: str | None = None)`.
- Produces (`evolve.py`): the reply's rule objects gain `"scope"` (unknown or missing → `persona`) and `SYSTEM` says a rule about *when or how much to speak first* is `proactive`; `PersonaEvolution(..., proactive_max_new: int = 2, proactive_max_active: int = 10)`. `max_new`/`max_active` count persona-scope rules only; proactive proposals have their own two caps; `origin='owner'` rules count toward neither. A full persona budget no longer skips the pass when proactive room remains.
- Produces two owner-turn tools (`risk = "safe"`, flat schemas so voice gets them, refused off an owner turn by the origin gate and by the shared turn-row check):
  - `QuietUntil(quiet: Quiet, store: Store)` — `quiet_until`, `{until: string, why: string}`; `until` is ISO-8601 local time, `""` → end of the local day, `"now"` → clear the hold; unparsable or past → end of the local day; capped at 30 days; `by="owner"`; calls `mark_stopped`. Description names the phrases: 그만, 오늘은 조용히, 말 걸지 마.
  - `ProactivePreference(rules: LearnedRules)` — `proactive_preference`, `{rule: string, key: string}`; adds `Proposal(body=rule, evidence=(), supersession_key=key or None, scope="proactive", origin="owner")` at once; a body `has_url` flags is refused. Description names: 좀 덜 말해, 더 자주 말해도 돼, 아침엔 말 걸지 마.

- [ ] **Step 1: Write failing tests** — rules/loader: `test_proactive_rules_render_under_their_heading`, `test_file_with_no_proactive_rules_has_no_heading`, `test_rebuild_restores_scope_from_the_heading` (Review Focus 5: write both scopes, delete the db, `rebuild` → same scopes), `test_load_persona_leaves_proactive_rules_out`, `test_load_proactive_rules_reads_only_its_section`, `test_owner_rule_supersedes_by_key`; evolve: `test_proactive_proposals_have_their_own_cap` (3 persona + 3 proactive proposed, `max_new=3` → 3 and 2 added), `test_owner_rules_do_not_spend_either_cap`, `test_unknown_scope_falls_back_to_persona`, `test_full_persona_budget_does_not_block_a_proactive_rule`; tools: `test_quiet_until_empty_is_end_of_local_day`, `test_quiet_until_a_named_time`, `test_quiet_until_now_clears_the_hold`, `test_quiet_until_a_past_time_is_end_of_day`, `test_quiet_marks_recent_messages_stopped`, `test_preference_writes_an_owner_proactive_rule_at_once` (bullet under the heading; row `scope='proactive'`, `origin='owner'`), `test_preference_is_outside_the_weekly_cap`, `test_both_tools_are_refused_off_an_owner_turn` (`untrusted`, `agent`, and a wake turn — nothing changes), `test_refused_when_the_turn_row_is_ambient`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement**; wire both tools and the context's rules; close the reachable entries.
- [ ] **Step 4: Run** + suite — PASS.
- [ ] **Step 5: Commit** `persona: when and how much she speaks first is learned, capped apart, and the owner can turn it up, down or off in words`.

### Task 11: Admin — the Proactive view (§4) — **standard**

**Files:**
- Modify: `daemon/admin/activity.py`, `daemon/admin/routes.py`, `daemon/admin/static/index.html` (a `view-proactive` section; the `proactive` nav entry opens it in wake mode and keeps today's Activity filter in pipeline mode), `daemon/config.py` + `daemon/admin/settings_io.py` (two prices)
- Test: `tests/test_admin_activity.py`, `tests/test_admin.py`, `tests/test_config.py`

**Interfaces:**
- Consumes: `Journal`, `Quiet`, `rails.messages_today`/`wakes_today`, `Store.active_persona_rules(scope="proactive")`.
- Produces settings: `proactive_price_in: float` (`DAEMON_PROACTIVE_PRICE_IN`, USD per million input tokens, default `0.0`), `proactive_price_out: float` (`DAEMON_PROACTIVE_PRICE_OUT`, default `0.0`) — the repo holds no price table, so the owner supplies it.
- Produces: `wakes_payload(store, journal: Journal, quiet: Quiet, settings, now) -> dict` with keys `mode`, `wakes` (today's entries: `at`, `trigger`, `looked`, `sent`, `held`, `refused`, `quiet_why`, `next_wake_at`, `next_why`, `failed`), `quiet` (`{until, by, why}` or `null`), `fuses` (`{"messages": {"used", "max": 30}, "wakes": {"used", "max": 100}}`), `usage` (`{"input_tokens", "output_tokens", "cost_usd"}`; `cost_usd` is `null` when both prices are 0), `rules` (id, body, origin), `later` (open held items).
- Produces routes: `GET /admin/api/proactive/wakes`; `POST /admin/api/proactive/quiet {"until": "<ISO>" | null}` — a time sets a hold `by="admin"`, `null` clears it.
- Copy, English only: section title `PROACTIVE`, cards `WAKES TODAY`, `QUIET`, `FUSES`, `MODEL USAGE`, `LEARNED RULES`, `LATER`; buttons `Pause until tomorrow`, `Resume`; empty states `No wakes yet today.`, `Not paused.`

- [ ] **Step 1: Write failing tests** — `test_wakes_payload_lists_todays_wakes_from_the_journal`, `test_payload_carries_both_fuse_counts`, `test_cost_is_null_without_a_price_and_computed_with_one` (1,000,000 in at 0.30 and 500,000 out at 2.50 → 1.55), `test_payload_lists_proactive_rules_with_their_origin`, `test_admin_pause_sets_and_clears_the_hold`, `test_proactive_view_has_no_hangul_copy` (the `view-proactive` section's literal text).
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** + suite — PASS; open the admin in a browser against a data dir holding a journal and check the view (ask the owner before anything that takes focus).
- [ ] **Step 5: Commit** `admin: the day's wakes, the hold, both fuses, what it cost and what she has learned`.

### Task 12: Replay — read what she would have said before she says it (§7) — **standard**

**Files:**
- Create: `evals/proactive_replay.py`
- Modify: `evals/CLAUDE.md` (one entry)
- Test: `tests/test_proactive_replay.py`

**Interfaces:**
- Consumes: `Wake`, `WakeSchedule`, `wake_registry`, `assemble`, `outcomes.settle` — the real ones; only the edges are replaced.
- Produces: `ReplayRefused(RuntimeError)`; `guard(source: Path, work: Path, resident: Path) -> None` (refuses when `work` is, or is inside, `source` or `resident`); `copy_store(source: Path, work: Path) -> Path` (sqlite's backup API from a `mode=ro` connection, never `cp`; plus the `memory/` and `persona/` markdown trees); `ReplayMessage(at: datetime, kind: str, route: str, text: str, grounds: tuple[str, ...], why: str)`; `ReplayReport(messages: list[ReplayMessage], silences: list[tuple[datetime, str]], violations: list[str])`; `async replay(work: Path, *, day: date, step: timedelta, meeting: tuple[time, time] | None, gateway, search: bool = False, owner_names, assistant_names) -> ReplayReport`; `check(report, *, meeting, owner_names, assistant_names) -> list[str]`; `format_report(report) -> str`.
- CLI: `python3 -m evals.proactive_replay --source <data dir> --day YYYY-MM-DD [--step 10] [--meeting 14:00-15:00] [--search] [--json]`. The work dir is always a fresh temp dir; `resident` is the configured `Settings().data_dir`. Edges: delivery records instead of sending (rows go into the copy, so "herself today" is real); presence is scripted (at the keyboard; inside `--meeting`, `mic_busy=True` and `foreground_app="zoom.us"`); `search_news` and `calendar_read` are not offered unless `--search`. The clock is the stepped `now` passed down — nothing reads the wall clock.
- `check` flags, from the anti-goals: text matching `이야기 안 한 지|소식 끊긴 지`; a message with no grounds; a message that names an owner or assistant name followed by `소식|이야기|근황`; any `local_speaker`/`both` route inside the meeting window.

- [ ] **Step 1: Write failing tests** — `test_replay_never_touches_the_source` (sha256 of every file under the source, WAL included, equal before and after), `test_replay_refuses_a_work_dir_inside_the_source`, `test_replay_refuses_the_resident_data_dir`, `test_clock_steps_hide_later_messages` (a 15:00 message is absent from the 14:00 wake's prompt), `test_nothing_is_voiced_inside_the_meeting_window` (scripted model picks `voice` at 14:30 → route `telegram`, no violation), `test_check_flags_the_old_template` (`"llm-wiki 이야기 안 한 지 좀 됐네요"`), `test_check_flags_owner_as_topic` (`"김대현 님 소식 요즘은 좀 들으셨어요?"`), `test_report_lists_every_silent_wake_with_its_why`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** + suite — PASS.
- [ ] **Step 5: Run it for real** against the owner's data dir as `--source` (the resident untouched), one recent day, `--meeting` set, real model; paste `format_report`'s output into the PR with the run's conditions (model, date, step, counts) as `evals/CLAUDE.md` requires. Report every violation; do not tune the prompt in this task to hide one.
- [ ] **Step 6: Commit** `evals: replay a day through the wake and list what she would have said`.

---

## Final check (after Task 12)

- [ ] `DAEMON_PROACTIVE_MODE` still defaults to `pipeline`; the owner reads Task 12's report and flips it themselves. Removing the pipeline, `Task.PROACTIVE_JUDGE` and its settings is a follow-up, not this plan.
- [ ] Update `docs/ARCHITECTURE.md` (proactivity section, data flow), `daemon/CLAUDE.md` and `daemon/RECIPES.md` pointers for the new files; `python3 scripts/check_docs.py`.
- [ ] ADR 0024 reads as one decision: schema v11, the wake exception to non-negotiable 10, the replacement of non-negotiable 7, and what would change our mind.
- [ ] One PR per task is fine; never merge without the owner's go-ahead.
