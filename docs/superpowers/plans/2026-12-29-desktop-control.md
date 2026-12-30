# Desktop Control by Voice (Phase 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The daemon's voice session can open, click, scroll, press keys and type on the owner's Mac, several steps per spoken request, in its own persona.

**Architecture:** One model-facing tool, `desktop(steps=[...])`, with Opensky's contract. A pure `plan` module validates a batch; a `BatchRunner` executes it against a `DesktopDriver` protocol whose only real implementation calls macOS Accessibility and CGEvent off the event loop. The tool goes through the existing registry, policy, runner and audit row. The voice loop moves to `gemini-live-1` first, as its own verified step.

**Tech Stack:** Python 3.13, `pyobjc` (Quartz, ApplicationServices, Cocoa), the existing `GeminiLiveSession` / `VoiceConversation`, pytest with fakes. No new process, no Node.

**Spec:** `docs/superpowers/specs/2026-12-29-desktop-control-design.md` — read it before any task. Measurements behind it: `evals/voice_desktop_control_spike.py`.

## Global Constraints

- macOS only. Every macOS import is inside `daemon/desktop/macos.py` or guarded; `import daemon.desktop.plan` must work on Linux CI.
- Only `daemon/app.py` imports an implementation (`docs/CONTRACTS.md` layering rule). `daemon/tools/desktop.py` and `daemon/voice/conversation.py` see protocols.
- Every call into macOS runs off the event loop (`asyncio.to_thread`) under a hard timeout. A hung app must cost one step, never the daemon.
- A click or a key is sent **at most once**. No automatic retry anywhere.
- Every executed batch leaves a `tool_calls` audit row (CONTRACTS 12) — the tool is run only through `Companion.run_tools`, or through the same `ToolRunner` for a held batch.
- The tool is offered on the **voice** surface only, and only when the live model is in `DESKTOP_VOICE_MODELS = {"gemini-live-1", "gemini-3.8-live"}`.
- Coordinates from the model are 0–1000 per axis on the picture of the display the step names (default the main one), origin top-left. (Tasks 0–5 were built main-display-only; Task 5b changes it.)
- Confirmation is asked for `pay` and `delete` only.
- Tests never touch the network, a key, a microphone, the real accessibility API or the real pointer. Anything that does lives in `evals/`.
- Run `python3 -m pytest`, `python3 -m ruff check .` and `python3 scripts/check_docs.py` before each commit. A test that *hangs* after a change is a finding, not flakiness: run the touched test file under `timeout 120` before and after.
- **Existing tests will break in ways this plan did not predict** (positional arguments, arity, payload snapshots). When one does: measure how many, fix the ones that assert the old behaviour this plan deliberately changes, and stop and report anything else.

## Review Focus

1. **An app that does not answer accessibility.** A busy or hung front app makes `AXUIElementCopy…` block. Expected: the step is reported "not sent, the app did not answer", the batch stops, the daemon keeps talking. (Task 4 test `test_a_driver_call_that_hangs_costs_one_step`.)
2. **Hangul and emoji in `type`.** `"안녕하세요 👍🏽"` must arrive whole: chunks never split a grapheme cluster or a surrogate pair. (Task 5 test `test_typing_chunks_never_split_a_grapheme`.)
3. **A scaled (Retina) display.** 0–1000 maps to *points* of the main display, the unit CGEvent takes — not to the pixels of the JPEG the model saw. (Task 4 test `test_grid_maps_to_points_not_pixels`.)
4. **Nothing in front.** No focused window (Finder desktop, a full-screen video, the login window). Expected: a named click is "not sent, no window in front"; `open` and `press` still work. (Task 4 test `test_a_named_click_with_no_front_window_is_not_sent`.)
5. **A password field has the keyboard.** `type` into a secure text field is refused with a reason, whatever the model intended. (Task 4 test `test_type_is_refused_into_a_secure_field`.)

---

## File structure

| File | Responsibility |
|---|---|
| `daemon/desktop/__init__.py` | empty |
| `daemon/desktop/plan.py` | the contract: parse, validate, cut, describe, ask-first rule. Pure. |
| `daemon/desktop/driver.py` | `DesktopDriver` protocol and its value types |
| `daemon/desktop/runner.py` | `BatchRunner`: executes a validated batch against a driver |
| `daemon/desktop/macos.py` | the one real driver: Accessibility + CGEvent via pyobjc |
| `daemon/desktop/confirm.py` | `Confirmations`: the held batch (the model judges the yes: spec §5) |
| `daemon/tools/desktop.py` | `DesktopTool` (the `Tool`) and the `DesktopControl` protocol the voice loop sees |
| `daemon/tools/schema.py` | gains `DESKTOP_TOOL_NAME = "desktop"` |
| `daemon/voice/gemini_live.py` | accepts `BLOCKING`; declares it by default on async-default models |
| `daemon/voice/conversation.py` | mic rule on live-1, frames for the whole session, stop-by-speech, confirmation |
| `daemon/companion.py` | voice surface admits `desktop`; `DESKTOP_CONTRACT` prompt block |
| `daemon/config.py` | `DAEMON_DESKTOP_ENABLED`, `DESKTOP_VOICE_MODELS` |
| `daemon/app.py` | builds the driver, runner, tool; wires them into the voice runtime |
| `daemon/cli.py` | `doctor` check `desktop`; `setup` opens the Accessibility pane |
| `evals/voice_live1_loop_spike.py` | Task 2's live measurement |
| `evals/desktop_driver_live.py`, `evals/fixtures/desktop_window.py` | Task 5's real-machine check |
| `evals/voice_desktop_loop_spike.py` | Task 9's end-to-end numbers |

---

### Task 0: Does the Accessibility grant reach the resident? (go / no-go)

The whole plan assumes a grant on `Daemon.app` (`ai.daemon.app`) makes the Python it launches trusted. Unverified. Settle it before writing anything else.

**Files:**
- Create: `daemon/desktop/__init__.py`, `daemon/desktop/access.py`
- Modify: `daemon/cli.py` (next to `_screen_check`, ~line 1682), `daemon/config.py`
- Test: `tests/test_desktop_access.py`, `tests/test_cli.py`, `tests/test_config.py`

**Interfaces:**
- Produces: `daemon.desktop.access.accessibility_trusted(*, probe: Callable[[], bool] | None = None) -> bool` — `False` off macOS, never prompts, never raises. `Settings.desktop_enabled: bool` (`DAEMON_DESKTOP_ENABLED`, default `False`). `DESKTOP_VOICE_MODELS: frozenset[str]` in `daemon/config.py`. `daemon.cli._desktop_check(settings) -> Check`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_desktop_access.py
def test_untrusted_when_the_probe_says_no():
    assert accessibility_trusted(probe=lambda: False) is False

def test_a_probe_that_raises_reads_as_untrusted():
    def boom() -> bool: raise OSError("no framework")
    assert accessibility_trusted(probe=boom) is False

# tests/test_cli.py
def test_doctor_desktop_off_is_ok(settings): ...          # Check("desktop", True, "off (DAEMON_DESKTOP_ENABLED=true to turn it on)")
def test_doctor_desktop_on_without_grant_fails(settings, monkeypatch): ...
    # detail contains "Privacy & Security > Accessibility" and "Daemon"
def test_doctor_desktop_on_wrong_model_fails(settings): ...
    # DAEMON_GEMINI_LIVE_MODEL=gemini-3.1-flash-live-preview -> ok False, detail names the model
```

`tests/test_config.py`: `DAEMON_DESKTOP_ENABLED=true` with `DAEMON_SCREEN_ENABLED=false`, or with tools off, is a validation error naming both variables (same shape as the existing `screen_enabled and not tools_enabled` rule at `config.py:1174`).

- [ ] **Step 2: Run them, expect import errors**

Run: `python3 -m pytest tests/test_desktop_access.py tests/test_cli.py -k desktop -q`

- [ ] **Step 3: Implement**

`accessibility_trusted` calls `AXIsProcessTrusted` from `ApplicationServices` (add `pyobjc-framework-ApplicationServices>=10.0; sys_platform == 'darwin'` and `pyobjc-framework-Quartz>=10.0; sys_platform == 'darwin'` to both dependency lists in `pyproject.toml` that already carry `pyobjc-framework-Speech`). `_desktop_check` mirrors `_screen_check`'s wording and is added to the list `doctor` prints.

- [ ] **Step 4: Tests pass; lint; docs check**

- [ ] **Step 5: The real check, on the real resident — a person has to click**

Install this worktree's build as the resident (memory: *live-QA a worktree build* — the resident runs the installed tool, `.env` is cwd-relative). Set `DAEMON_DESKTOP_ENABLED=true`. Ask the owner to add **Daemon** under System Settings > Privacy & Security > Accessibility, then `launchctl kickstart -k gui/501/ai.daemon.default` and run `daemon doctor`.

Expected: `desktop  ok  on, Accessibility granted`.

**If it still reads untrusted after the grant and a restart: STOP.** Report it. The spec's fallback (a helper app that holds the grant) replaces Task 5's "in-process" assumption and the plan must be revised before going on. Do not work around it by granting Terminal or `python3`.

- [ ] **Step 6: Commit** — `desktop: a doctor check that says whether the resident may touch the screen`

---

### Task 1: `GeminiLiveSession` asks for `BLOCKING` on models that default to asynchronous

**Files:**
- Modify: `daemon/voice/gemini_live.py` (`TOOL_BEHAVIORS` ~line 169, `_warn_about_tool_behavior` ~347, `_function_declarations` ~1007, and the comment block at 116–167)
- Test: `tests/test_voice.py`

**Interfaces:**
- Produces: `TOOL_BEHAVIORS = ("NON_BLOCKING", "BLOCKING")`. `ASYNC_BY_DEFAULT_MODELS = frozenset({"gemini-live-1", "gemini-4-live", "gemini-3.8-live"})`. Constructor arguments unchanged.

- [ ] **Step 1: Failing tests** (use the fake `connect` the file's existing setup tests use)

```python
def test_live_1_declares_every_tool_blocking_unless_told_otherwise():
    # model="gemini-live-1", tools=[spec], tool_behavior=""
    assert all(d["behavior"] == "BLOCKING" for d in declarations(setup))

def test_3_1_still_sends_no_behavior_field():
    # model="gemini-3.1-flash-live-preview" -> "behavior" not in any declaration

def test_an_explicit_behavior_wins_on_live_1():
    # tool_behavior="NON_BLOCKING" -> "NON_BLOCKING"

def test_blocking_is_an_accepted_value():
    GeminiLiveSession(api_key="k", model="gemini-live-1", tool_behavior="BLOCKING")
```

- [ ] **Step 2: Run, expect failures** — `python3 -m pytest tests/test_voice.py -k "behavior or blocking" -q`

- [ ] **Step 3: Implement.** Match the model on its bare id (strip a leading `models/`). `_warn_about_tool_behavior` keeps its warning for `NON_BLOCKING` and says nothing for `BLOCKING`. Rewrite the comment block: 3.1 only ever blocked; the three models above are `NON_BLOCKING` unless asked (aistudio.google.com/docs/live-api/tools, read 2026-12-29); cite `evals/voice_desktop_control_spike.py` for the 16/16 explicit-`BLOCKING` arm.

- [ ] **Step 4: Tests pass.** Then `timeout 300 python3 -m pytest tests/test_voice.py tests/test_voice_conversation.py -q`.

- [ ] **Step 5: Commit** — `voice: ask gemini-live-1 to block on a tool call, as 3.1 always did`

---

### Task 2: The voice loop, measured on `gemini-live-1` — and the microphone rule it breaks

On live-1 the model speaks *before* the tool call (39/40). `_forward_microphone` drops the microphone only `while self._answering_tool and not self._generating` — written for a call that arrives before any audio. With audio already flowing, `_generating` is true, the microphone stays live during the tool round, and 3.1's measured failure (room sound cancels the pending call; the result is never spoken) is the expected consequence. Measure it, then fix it.

**Files:**
- Create: `evals/voice_live1_loop_spike.py`
- Modify: `daemon/voice/conversation.py` (`_run_tool_call` ~1551, `_forward_microphone` ~929), `evals/CLAUDE.md`
- Test: `tests/test_voice_conversation.py`

**Interfaces:**
- Produces: `VoiceConversation._tool_running: bool` — true from just before `run_tools` is awaited until `send_tool_response` has returned. Task 7 relies on it.

- [ ] **Step 1: Write the spike.** Drive the real `VoiceConversation` the way `evals/vertex_live_spike.py`'s `_conversation_turn` does (a fake `AudioIO`), with the `say`-generated request and real-time pacing from `evals/voice_desktop_control_spike.py` (`_tts_pcm`, 30 ms chunks at 1x, zero-PCM afterwards). One flat fake tool that sleeps `--tool-seconds` (default 1.5) and returns a fixed fact. Two arms, interleaved trial by trial, N=8: **quiet** (zero-PCM during the tool round) and **room** (a second `say` clip mixed in during the tool round). Count per arm: tool ran, `server cancelled tool calls` seen, the fact spoken afterwards, first-audio ms. Print counts and a Fisher exact p for "spoken afterwards", quiet vs room.

- [ ] **Step 2: Run it on the unmodified loop**

Run: `python3 -m evals.voice_live1_loop_spike --env ~/Daemon/.env --model gemini-live-1`
Record the table. **If the room arm loses no answers (8/8 spoken), stop and report** — the premise of the fix is wrong on this model, and Steps 3–5 are skipped.

- [ ] **Step 3: Failing unit test**

```python
async def test_the_microphone_is_dropped_while_a_tool_runs_even_after_audio_began():
    # session yields: audio chunk, then ToolCall; the tool blocks on an Event.
    # feed microphone chunks while it is blocked.
    assert session.sent_audio_during_tool == []
    # release the tool; after send_tool_response, the next chunk is forwarded.
    assert session.sent_audio_after_tool != []
```

- [ ] **Step 4: Implement.** Set `self._tool_running` around the `run_tools` await and the `send_tool_response` in `_run_tool_call` (a `try/finally`). In `_forward_microphone`, drop while `self._tool_running` in addition to the existing condition; keep the `speech_gate.reset()` the existing branch does. Do not touch the `set_mood` path.

- [ ] **Step 5: Re-run the spike.** Expected: room arm's "spoken afterwards" is no longer worse than quiet. Report both tables with the p-value; if the two runs cannot be told apart, say so in those words.

- [ ] **Step 6:** Add the row to `evals/CLAUDE.md`, put the measured tables in the spike's docstring. `timeout 300 python3 -m pytest tests/test_voice_conversation.py -q`.

- [ ] **Step 7: Commit** — `voice: the microphone yields for the whole tool round, now that live-1 speaks first`

---

### Task 3: The contract — `daemon/desktop/plan.py`

**Files:**
- Create: `daemon/desktop/plan.py`
- Modify: `daemon/tools/schema.py` (add `DESKTOP_TOOL_NAME = "desktop"` beside `DELEGATE_TOOL_NAME`)
- Test: `tests/test_desktop_plan.py`

**Interfaces:**
- Produces:

```python
ACTIONS = ("open", "move", "click", "double_click", "right_click", "scroll", "press", "type", "wait")
EFFECTS = ("none", "pay", "delete", "send", "move", "run", "agree")
MAX_STEPS, MAX_TYPE_CHARS, SCROLL_LIMIT, GRID = 8, 5000, 3000, 1000

@dataclass(frozen=True, slots=True)
class Step:
    action: str
    effect: str
    name: str | None = None
    x: int | None = None
    y: int | None = None
    dy: int | None = None
    text: str | None = None

@dataclass(frozen=True, slots=True)
class Chord:
    modifiers: tuple[str, ...]   # from ("primary", "ctrl", "alt", "shift", "meta"), no repeats
    key: str                     # one entry of KEYS

class PlanError(ValueError): ...            # message is written for the model

def desktop_parameters() -> dict[str, Any]              # the JSON schema of the tool
def parse_batch(arguments: Mapping[str, Any]) -> tuple[Step, ...]
def cut_for_fresh_look(steps: Sequence[Step]) -> tuple[tuple[Step, ...], int]   # (kept, dropped)
def parse_chord(text: str) -> Chord
def asks_first(step: Step, control_name: str | None) -> bool
def describe(step: Step) -> str             # one line, for the audit preview and results
```

- [ ] **Step 1: Failing tests.** One test per rule; the values below are the spec's.

```python
def test_a_whole_batch_is_rejected_for_one_bad_step():
    with pytest.raises(PlanError):
        parse_batch({"steps": [{"action": "scroll", "effect": "none", "dy": 200},
                               {"action": "fly", "effect": "none"}]})

@pytest.mark.parametrize("steps", [[], [{"action": "wait", "effect": "none"}] * 9])
def test_one_to_eight_steps(steps): ...                      # PlanError

def test_effect_is_required_and_must_be_known(): ...         # missing -> PlanError; "nuke" -> PlanError
def test_coordinates_are_integers_from_0_to_1000(): ...      # x=1001, x=-1, x=12.5 -> PlanError
def test_a_click_needs_a_name_or_a_point(): ...              # {"action":"click","effect":"none"} -> PlanError
def test_a_click_may_carry_both_name_and_point(): ...        # ok: name="내보내기", x=630, y=700
def test_move_needs_a_point(): ...
def test_scroll_dy_is_an_integer_within_3000(): ...          # 3001, 0.5 -> PlanError; -3000 ok
def test_type_text_is_1_to_5000_chars(): ...
def test_marks_and_capture_actions_are_unknown_in_phase_1(): # label, box, line, copy_region, record
def test_open_needs_a_name(): ...

def test_chord_aliases():
    assert parse_chord("cmd+shift+t") == Chord(("primary", "shift"), "t")
    assert parse_chord("Esc") == Chord((), "escape")
def test_chord_takes_exactly_one_key(): ...                  # "cmd+a+b", "cmd+", "" -> PlanError

def test_a_click_after_an_input_waits_for_a_fresh_look():
    steps = parse_batch({"steps": [
        {"action": "click", "effect": "none", "name": "파일"},
        {"action": "click", "effect": "none", "name": "저장"},
        {"action": "type", "effect": "none", "text": "x"}]})
    assert cut_for_fresh_look(steps) == (steps[:1], 2)
def test_wait_and_move_do_not_force_a_fresh_look(): ...      # move, wait, click -> kept all 3, dropped 0
def test_type_then_press_is_not_cut(): ...                   # only a *click* after an input is cut

@pytest.mark.parametrize("effect", ["pay", "delete"])
def test_pay_and_delete_ask_first(effect): ...
@pytest.mark.parametrize("effect", ["none", "send", "move", "run", "agree"])
def test_other_effects_do_not_ask(effect): ...
@pytest.mark.parametrize("name", ["삭제", "휴지통으로 이동", "결제하기", "Delete", "Move to Trash", "Buy now"])
def test_a_control_named_like_delete_or_pay_asks_whatever_the_effect(name):
    assert asks_first(Step("click", "none", name="x"), name) is True
def test_a_deleting_chord_asks(): ...                        # press "cmd+backspace", effect "none" -> True
def test_ordinary_names_do_not_ask(): ...                    # "저장", "Export", "삭제 취소"? -> see Step 3
```

- [ ] **Step 2: Run, expect import error** — `python3 -m pytest tests/test_desktop_plan.py -q`

- [ ] **Step 3: Implement.** No macOS imports. The name lexicon matches on whole words / Korean stems and is deliberately one-sided: a false "ask" costs a question, a false "run" deletes something — so "삭제 취소" asks. Deleting chords: `primary+backspace`, `primary+delete`, `primary+shift+backspace`, `primary+alt+backspace`, `shift+delete`. `KEYS` and the alias table follow Opensky's `app/commands.js` (letters, digits, `enter`, `escape`, `tab`, `space`, `backspace`, `delete`, arrows, `home`, `end`, `pageup`, `pagedown`, `f1`–`f12`); `cmd`→`primary`, `option`→`alt`, `esc`→`escape`, `return`→`enter`. `PlanError` messages name the step index and what a valid step looks like.

- [ ] **Step 4: Tests pass**

- [ ] **Step 5: Commit** — `desktop: the batch contract, validated whole before anything is sent`

---

### Task 4: The driver protocol and `BatchRunner`

**Files:**
- Create: `daemon/desktop/driver.py`, `daemon/desktop/runner.py`
- Test: `tests/test_desktop_runner.py` (with a `FakeDriver` defined in the test file)

**Interfaces:**
- Consumes: `Step`, `Chord`, `parse_chord`, `describe`, `GRID` from Task 3.
- Produces:

```python
# driver.py
@dataclass(frozen=True, slots=True)
class Front:
    pid: int
    app: str
    window: int            # window id of the focused window; 0 = none

@dataclass(frozen=True, slots=True)
class Control:
    ref: int               # opaque to the runner; valid for this driver's last `controls()` only
    role: str              # button | link | checkbox | tab | radio | menuitem | switch
    name: str
    x: int; y: int; w: int; h: int     # points, main display

@dataclass(frozen=True, slots=True)
class OwnerInput:
    keys: int              # keyboard events the owner has made, monotonically increasing
    button_down: bool

class DesktopDriver(Protocol):      # every method is synchronous and may block
    def front(self) -> Front: ...
    def controls(self, front: Front) -> list[Control]: ...
    def press(self, control: Control) -> bool: ...        # False: it is no longer that control
    def focus_is_secure(self) -> bool: ...
    def screen(self) -> tuple[int, int]: ...              # main display, points
    def move(self, x: int, y: int) -> None: ...
    def click(self, x: int, y: int, *, count: int, button: str) -> None: ...   # borrows the pointer and returns it
    def scroll(self, dy: int) -> None: ...
    def chord(self, chord: Chord) -> None: ...
    def type_text(self, text: str) -> None: ...
    def open(self, name: str) -> None: ...                # raises LookupError when nothing is called that
    def owner_input(self) -> OwnerInput: ...

# runner.py
@dataclass(frozen=True, slots=True)
class StepOutcome:
    step: Step
    sent: bool
    how: str               # "accessibility" | "pointer" | "keyboard" | "open" | "wait" | ""
    note: str              # why not, when not sent; what was pressed, when it was

@dataclass(frozen=True, slots=True)
class Report:
    outcomes: tuple[StepOutcome, ...]
    stopped: str           # "" | "owner_spoke" | "owner_took_over" | "target_changed" | "not_answering"
    unsent: int            # steps after the stop that were never tried
    def text(self) -> str: ...     # what the model reads

class BatchRunner:
    def __init__(self, driver: DesktopDriver, *, call_timeout: float = 2.0,
                 settle: float = 0.05, wait_seconds: float = 0.4) -> None: ...
    async def names(self, steps: Sequence[Step]) -> tuple[str | None, ...]
        # the control each click would press right now, for `asks_first`; sends nothing
    async def run(self, steps: Sequence[Step], *, should_stop: Callable[[], bool]) -> Report
```

- [ ] **Step 1: Failing tests**

```python
async def test_a_named_click_presses_through_accessibility_and_leaves_the_pointer():
    # one control named "내보내기"; step click name="내보내기"
    assert driver.pressed == ["내보내기"] and driver.clicks == []
    assert report.outcomes[0].how == "accessibility"

async def test_a_name_with_no_match_falls_back_to_its_point():       # how == "pointer"
async def test_a_name_with_no_match_and_no_point_is_not_sent():      # note lists the names that were found
async def test_two_controls_with_the_name_and_no_point_is_not_sent() # nothing pressed, note says "2 match"
async def test_name_matching_ignores_case_and_surrounding_space():
async def test_grid_maps_to_points_not_pixels():
    # screen() == (1512, 982); click x=500, y=500 -> driver.clicks == [(756, 491, 1, "left")]
async def test_double_and_right_click():                              # count=2 ; button="right"
async def test_a_changed_front_window_stops_the_batch_before_the_next_input():
    # front() returns window 7, then window 9 before step 2 -> stopped == "target_changed", unsent == 1
async def test_a_control_that_is_no_longer_that_control_is_not_pressed_twice():
    # press() returns False -> sent False, and press was called exactly once
async def test_should_stop_is_checked_before_every_step():            # stopped == "owner_spoke", nothing sent after
async def test_the_owner_typing_pauses_the_batch():                   # owner_input().keys rises -> "owner_took_over"
async def test_a_held_mouse_button_pauses_the_batch():
async def test_the_daemons_own_typing_is_not_read_as_the_owner():
    # keys rises by exactly what the runner sent -> no pause
async def test_a_driver_call_that_hangs_costs_one_step():
    # front() blocks on a threading.Event; call_timeout=0.05 -> stopped == "not_answering", run() returns
async def test_a_named_click_with_no_front_window_is_not_sent():      # Front(window=0); open and press still sent
async def test_type_is_refused_into_a_secure_field():                 # focus_is_secure() True -> sent False
async def test_open_of_an_unknown_app_is_reported_not_raised():       # LookupError -> sent False, note names it
async def test_wait_sleeps_and_sends_nothing():
async def test_nothing_is_ever_retried():                             # every driver method called at most once per step
```

- [ ] **Step 2: Run, expect import error** — `python3 -m pytest tests/test_desktop_runner.py -q`

- [ ] **Step 3: Implement.** Each driver call goes through one helper, `await asyncio.wait_for(asyncio.to_thread(fn, *args), self._call_timeout)`; a timeout sets `stopped="not_answering"` and returns — the thread is abandoned, not joined. The runner reads `front()` once at the start and again before each input step. Owner-input baseline is read at the start and re-based after each of the runner's own keyboard steps. `Report.text()` is plain sentences, one per step ("Sent: pressed '내보내기'." / "Not sent: no control is named '저장'. Found: 취소, 내보내기, 공유."), then one line for `stopped` and `unsent`.

- [ ] **Step 4: Tests pass** — and `timeout 120 python3 -m pytest tests/test_desktop_runner.py -q` exits by itself (the hang test must not leak a blocked thread into interpreter shutdown: release the Event in a fixture finaliser).

- [ ] **Step 5: Commit** — `desktop: a runner that sends each step once and stops when the target moves`

---

### Task 5: The macOS driver

**Files:**
- Create: `daemon/desktop/macos.py`, `evals/desktop_driver_live.py`, `evals/fixtures/desktop_window.py`
- Test: `tests/test_desktop_macos.py`
- Modify: `evals/CLAUDE.md`

**Interfaces:**
- Consumes: `DesktopDriver`, `Front`, `Control`, `OwnerInput`, `Chord`.
- Produces: `MacDesktopDriver(*, node_budget: int = 256, control_budget: int = 64, read_timeout: float = 0.24, press_timeout: float = 0.25)` implementing `DesktopDriver`; module-level pure helpers `typing_chunks(text: str) -> list[str]` and `key_code(key: str) -> int`.

- [ ] **Step 1: Failing tests for the pure parts** (importable on Linux: the pyobjc imports live inside `MacDesktopDriver.__init__`)

```python
def test_typing_chunks_never_split_a_grapheme():
    chunks = typing_chunks("안녕하세요 👍🏽 한글 조합 테스트" * 4)
    assert "".join(chunks) == "안녕하세요 👍🏽 한글 조합 테스트" * 4
    assert all(len(c.encode("utf-16-le")) // 2 <= 20 for c in chunks)
    assert not any(c.startswith("\U0001F3FD") for c in chunks)      # a skin-tone modifier never leads
def test_a_single_grapheme_longer_than_the_limit_is_its_own_chunk(): ...
def test_key_codes_for_the_named_keys(): ...     # enter 36, escape 53, tab 48, space 49, backspace 51
def test_an_unknown_key_is_a_lookup_error(): ...
```

- [ ] **Step 2: Run, expect failures**

- [ ] **Step 3: Implement the driver.** What each method must do — the calls are Opensky's (`app/controls/mac.js`, `app/native.js`), reached through pyobjc:

  - `front`: `NSWorkspace.frontmostApplication` for pid/name; the app's `AXFocusedWindow` → its window number (0 if none).
  - `controls`: breadth-first from the focused window, `AXUIElementSetMessagingTimeout(read_timeout)`, stop at `node_budget` nodes / `control_budget` controls. Keep roles AXButton, AXLink, AXCheckBox, AXTab/AXTabButton, AXRadioButton, AXMenuItem, AXSwitch that have a name (title, else description) and an `AXPress` action. Never read `AXValue`; skip `AXSecureTextField` entirely. Hold the elements in a list on the driver; `Control.ref` is the index.
  - `press`: re-read role, name and frame of the held element; if any differ return `False`; else `AXUIElementPerformAction(AXPress)` under `press_timeout`.
  - `focus_is_secure`: system-wide `AXFocusedUIElement` role is `AXSecureTextField`.
  - `click`: remember `CGEventGetLocation`; warp, 15 ms, mouse down/up (click count set via `kCGMouseEventClickState`), 30 ms, warp back.
  - `chord`: virtual key code down/up with flags; `primary` is Command. Letters are looked up against the active layout (`TISCopyCurrentKeyboardInputSource` + `UCKeyTranslate`) so `cmd+c` is the key that types "c".
  - `type_text`: for each of `typing_chunks(text)`, a keyboard event with key code 0 and `CGEventKeyboardSetUnicodeString`, down then up.
  - `open`: `subprocess.run(["/usr/bin/open", "-a", name], ...)` with an argv list, never a shell; a folder name from {desktop, downloads, documents, pictures, movies} opens that folder; non-zero exit → `LookupError(name)`.
  - `owner_input`: `CGEventSourceCounterForEventType(kCGEventSourceStateHIDSystemState, kCGEventKeyDown)` and `CGEventSourceButtonState(..., kCGMouseButtonLeft)`. Post the driver's own events with a private event source so they do not count.

- [ ] **Step 4: Unit tests pass**

- [ ] **Step 5: The fixture window.** `evals/fixtures/desktop_window.py`: an AppKit window (pyobjc Cocoa) titled "Daemon desktop fixture" with four `NSButton`s — 취소, 저장, 내보내기, 공유 — coloured as in the spike, plus an `NSTextField` and an `NSSecureTextField`. Each press, and the text field's content on change, is appended as a JSON line to the path given by `--log`.

- [ ] **Step 6: The live check.** `evals/desktop_driver_live.py` starts the fixture as a subprocess, waits for its window to be frontmost, and drives `MacDesktopDriver` through a real `BatchRunner`, asserting against the fixture's log:
  1. named click "내보내기" → log shows 내보내기 pressed; pointer location unchanged before/after.
  2. coordinate click at the centre of 저장 → 저장 pressed; pointer returned to within 2 points.
  3. click into the text field, `type "안녕하세요 👍🏽 abc"` → field content equal.
  4. focus the secure field, `type "x"` → not sent.
  5. `chord cmd+a` then `type "z"` → field content "z".
  6. `SIGSTOP` the fixture, named click → `stopped == "not_answering"` within 3 s; `SIGCONT`, kill.
  Prints PASS/FAIL per line and exits non-zero on any FAIL.

Run: `python3 -m evals.desktop_driver_live` (needs Accessibility for whatever launches it — say so in the docstring).
Expected: six PASS. **A FAIL on 6 is a FAIL on Review Focus 1 — fix before going on.**

- [ ] **Step 7:** `evals/CLAUDE.md` row; lint; **Commit** — `desktop: the macOS driver, checked against a real window`

---

### Task 5b: Every display, as numbered stills

*Added 2026-12-29 with the amendment to the spec's §2 and §3 — read those two sections
first; the measurements are there and in `evals/voice_multi_display_spike.py`'s
docstring. This task overrides the Global Constraint "coordinates … on the main
display".*

**Files:**
- Create: `daemon/desktop/marks.py` (pure, imports on Linux), `daemon/desktop/look.py`, `evals/desktop_look_timing.py`
- Modify: `daemon/desktop/plan.py`, `daemon/desktop/driver.py`, `daemon/desktop/runner.py`, `daemon/desktop/macos.py`, `evals/CLAUDE.md`
- Test: `tests/test_desktop_marks.py`, `tests/test_desktop_look.py`, `tests/test_desktop_plan.py`, `tests/test_desktop_runner.py`, `tests/test_desktop_macos.py`

**Interfaces:**
- Consumes: `Step`, `parse_batch`, `desktop_parameters`, `Control`, `DesktopDriver`, `BatchRunner`, `Report`, `MacDesktopDriver`.
- Produces:

```python
# plan.py
class Step: ...; mark: int | None = None; display: int | None = None   # display: 1-based, None means 1
# parse_batch: a mapping with "action" and no "steps" is a batch of that one step.
# schema: "mark" integer >= 1 on the click actions; "display" integer 1..8 on click actions and move.
# A click needs mark, or name, or x and y. With mark given, name/x/y are accepted and ignored.

# driver.py
@dataclass(frozen=True, slots=True)
class Display:
    index: int                      # 1 = main, then left to right
    x: int; y: int; w: int; h: int  # points, global, origin the main display's top left
class Control: ...; pid: int = 0; window: int = 0     # whose it is; 0 = the front window's, as before
class DesktopDriver(Protocol):
    def displays(self) -> tuple[Display, ...]
    def visible_controls(self, *, limit_seconds: float) -> list[Control]
        # every on-screen window of every application, front-most window first; a control
        # covered by a window above it is left out; returns what it has at the deadline
    def raise_window(self, control: Control) -> bool   # its window in front and its app active
    def capture(self, long_edge: int) -> tuple[bytes, ...]
        # one JPEG-ready picture per display, in displays() order, taken together

# marks.py
MAX_MARKS_PER_DISPLAY = 40
class StaleMark(LookupError): ...     # issued once, not on the newest look
class UnknownMark(LookupError): ...   # never issued
@dataclass(frozen=True, slots=True)
class Mark: number: int; display: int; control: Control
class Marks:
    def issue(self, controls: Sequence[Control], displays: Sequence[Display]) -> tuple[Mark, ...]
        # a control belongs to the display holding its centre; the first 40 per display, in
        # the order given; numbers continue after the highest ever issued; this set alone is live
    def resolve(self, number: int) -> Mark
    def reset(self) -> None           # a new voice session starts again from 1

# look.py
@dataclass(frozen=True, slots=True)
class Look:
    pictures: tuple[bytes, ...]       # JPEG per display, numbers drawn on
    note: str                         # "Display 1 of 3 (main), display 2 of 3, …, in that order."
class Looker:
    def __init__(self, driver: DesktopDriver, marks: Marks, *, long_edge: int,
                 list_seconds: float = 0.35, timeout: float = 2.0) -> None
    async def look(self, *, force: bool = False) -> Look | None
        # None when the captured pixels equal the last look returned and force is False;
        # an unchanged look issues no new numbers

# runner.py
BatchRunner(driver, ..., marks: Marks | None = None)
# Report.stopped gains "stale_picture": a mark that is stale or unknown; nothing sent for that step.
```

- [ ] **Step 1: Measure before building — read-only, no input, no focus change.** `evals/desktop_look_timing.py`: on this Mac's real desktop, time (a) a walk of every on-screen window's controls under 0.35 s and under 1.0 s limits, (b) capturing all displays through ScreenCaptureKit, (c) drawing 40 numbers per display and JPEG-encoding at `screen_max_px`. N=10 each after 2 warm-ups. Print medians, min–max, controls listed per display and how many windows were cut by the deadline — **counts and roles only, never a control's name or a window title**, and write no picture to disk. If the median of (a)+(b)+(c) is over 600 ms, or the 0.35 s walk lists fewer than half of what the 1.0 s walk does, stop and report with the numbers instead of building on it.

- [ ] **Step 2: Failing tests** (fakes only; no macOS call)

```python
# marks
def test_numbers_are_never_reused_across_looks(): ...        # issue twice -> second set starts after the first's highest
def test_an_old_number_is_stale_and_a_new_one_resolves(): ...
def test_a_number_never_issued_is_unknown(): ...
def test_forty_per_display_in_the_order_given(): ...         # 50 controls on display 2 -> 40 marks there, the first 40
def test_a_control_belongs_to_the_display_holding_its_centre(): ...  # a negative-x display included
def test_reset_starts_again_from_one(): ...
# plan
def test_a_flat_step_is_a_batch_of_one(): assert parse_batch({"action": "click", "effect": "none", "mark": 7})[0].mark == 7
def test_a_click_with_only_a_mark_is_valid(): ...
def test_display_out_of_range_rejects_the_batch(): ...       # 0 and 9
def test_mark_and_display_are_in_the_schema(): ...
# runner (FakeDriver gains displays / raise_window / visible_controls)
async def test_a_marked_control_is_pressed_and_the_pointer_does_not_move(): ...
async def test_a_stale_mark_is_not_sent_and_says_stale_picture(): ...   # Report.stopped == "stale_picture"
async def test_a_mark_in_a_window_behind_raises_it_first(): ...         # raise_window called before press
async def test_a_mark_whose_window_will_not_raise_is_not_sent(): ...
async def test_typing_after_a_mark_in_another_app_goes_to_that_app(): ...  # no target_changed
async def test_coordinates_land_on_the_named_display(): ...  # display=2 at (-2056,0) 2056x1329: x=500,y=500 -> (-1028, 664)
async def test_a_display_that_is_not_connected_is_not_sent(): ...
async def test_names_gives_the_marked_controls_name(): ...   # so asks_first can judge it (spec §3, last bullet)
# look
async def test_a_look_has_one_picture_per_display_and_a_note_in_order(): ...
async def test_an_unchanged_screen_gives_no_look_and_keeps_the_numbers_live(): ...
async def test_force_gives_a_look_even_when_nothing_changed(): ...
async def test_a_capture_that_hangs_gives_no_look_within_the_timeout(): ...
```

- [ ] **Step 3: Run, expect failures.**

- [ ] **Step 4: Implement.**
  - Runner, a step with `mark`: resolve → if its window is not the front one, `raise_window` (failure: not sent) → `press` when `pressable`, else `click_control`; `double_click`/`right_click` → `click_control`. Every check Task 4 and 5 put before an act stays, with the batch's expected front becoming the marked control's app once it is raised.
  - `x`, `y` map into the frame of `displays()[display-1]`; the Task 4 clamp to the main display goes.
  - `MacDesktopDriver.visible_controls`: `CGWindowListCopyWindowInfo` (on-screen, layer 0) for order and occlusion; the Task 5 walk per window, reusing its node budget, roles and naming rules unchanged; the per-pid `AXManualAccessibility` / `AXEnhancedUserInterface` switch now also fires for the pid of any visible window. `capture`: ScreenCaptureKit, the way the spike's `_Kit` does it.
  - Drawing: the spike's `marks` arm is the measured rendering (tag size, colours, placement) — port it, do not redesign it. Pillow is already a darwin dependency; import it inside `look.py` functions.
  - Walk order when a display has more than 40: the front window's controls first, then by window order; within a window pressable controls before text, cells and images.

- [ ] **Step 5: Tests pass; re-run Step 1's timing with the product code** and put both sets of numbers in the eval's docstring and its `evals/CLAUDE.md` row.

- [ ] **Step 6:** full `python3 -m pytest`, `python3 -m ruff check .`, `python3 scripts/check_docs.py`. **Commit** — `desktop: every display, with a number on what can be pressed`

---

### Task 6: `DesktopTool`, the held confirmation, and wiring into the voice tool layer

> **Superseded in part (spec §5 as rewritten 2026-12-29).** `is_yes`, `owner_answered` and the local yes/no judgement below are gone: the model judges the answer and says yes by calling again with `confirmed: true`.

> **Amended 2026-12-29 (Task 5b, spec §3). Where this differs from the text below, this wins.**
> - `DesktopTool.__init__(runner, *, looker: Looker, confirmations, settle_seconds=0.35, max_batches=20)` — no `capture`. After a batch that sent anything: sleep, `looker.look(force=True)`, and the `ToolOutput` carries one image per display plus `look.note` appended to the text. Tests that use `capture` returning `b"jpeg"` use a fake looker instead.
> - `DesktopControl` gains `async def look_for_speech(self) -> Look | None` (`looker.look()`; Task 7 calls it) and `def new_request(self) -> None`.
> - A batch that ends `stale_picture`: the first time in a spoken request, return a forced fresh look with the text `"Not sent: that number is from an older picture. These are the screens now. Use a number drawn on them."` — never listing the live numbers. The second time before `new_request()`: no look, and `"Not sent. Tell the owner you could not find it, and ask what to press."` Tests for both.
> - `asks_first` is judged on `runner.names()` — which for a `mark` step is the marked control's name.
> - Batches are serialised: a second `run` while one is running is refused with a result, not queued. `BatchRunner.close()` is called at voice-runtime shutdown. The resident logs `accessibility_trusted()` once when the voice runtime is built (the go/no-go of Task 0 is read from that line).
> - When `desktop` is registered on the voice tool layer, `see_screen`, `start_screen_share` and `stop_screen_share` are not, and `Marks.reset()` runs at each new voice session. Tests for both.
> - `DESKTOP_CONTRACT` follows the amended §7 (number first, then name, then coordinates with the display).

**Files:**
- Create: `daemon/desktop/confirm.py`, `daemon/tools/desktop.py`
- Modify: `daemon/companion.py` (`specs`, ~line 537; new `DESKTOP_CONTRACT`), `daemon/app.py` (`_build_voice_runtime` ~2296, `_build_tools` ~3547, the `system_instruction` assembly ~2555), `tests/test_reachable.py`
- Test: `tests/test_desktop_confirm.py`, `tests/test_desktop_tool.py`, `tests/test_companion.py`, `tests/test_app.py`

**Interfaces:**
- Consumes: `parse_batch`, `cut_for_fresh_look`, `asks_first`, `describe`, `desktop_parameters`, `BatchRunner`, `Report`, `DESKTOP_TOOL_NAME`.
- Produces:

```python
# confirm.py
CONFIRM_TTL_SECONDS = 60.0
def is_yes(utterance: str) -> bool
@dataclass(frozen=True, slots=True)
class Held:
    steps: tuple[Step, ...]
    what: str                      # the line the model was told to ask about
    at: float
class Confirmations:
    def __init__(self, *, now: Callable[[], float] = time.monotonic) -> None
    def hold(self, steps: Sequence[Step], what: str) -> None     # replaces any earlier hold
    def pending(self) -> Held | None                             # None once the TTL has passed
    def answer(self, utterance: str) -> tuple[Step, ...] | None  # yes -> the steps; anything else -> None. Always clears.

# tools/desktop.py
class DesktopControl(Protocol):            # what VoiceConversation is handed (Task 7)
    def owner_spoke(self) -> None                    # stop the running batch before its next step
    def confirmation_pending(self) -> bool
    async def owner_answered(self, utterance: str) -> ToolOutput | None
        # runs the held batch on a yes and returns its result + picture; None otherwise

class DesktopTool:                         # implements Tool and DesktopControl
    spec: ToolSpec                         # name DESKTOP_TOOL_NAME, parameters desktop_parameters()
    risk: Risk = "guarded"
    def __init__(self, runner: BatchRunner, *, capture: Callable[[], Awaitable[bytes]],
                 confirmations: Confirmations, settle_seconds: float = 0.35,
                 max_batches: int = 20) -> None
    def preview(self, arguments) -> str    # describe() of each step, joined with "; "
    async def run(self, arguments) -> ToolOutput
    def new_request(self) -> None          # resets the per-request batch count and the repeat memory
```

- [ ] **Step 1: Failing tests — confirmations**

```python
@pytest.mark.parametrize("said", ["응", "그래", "네", "응, 지워", "어, 지워", "yes", "Yeah do it"])
def test_yes(said): assert is_yes(said)
@pytest.mark.parametrize("said", ["아니", "잠깐", "응 아니", "하지 마", "no", "", "그거 말고 다른 거", "어", "sure", "해", "지워", "좋아", "돼", "해 줘", "do it", "ok"])
def test_not_yes(said): assert not is_yes(said)
def test_a_hold_expires_after_a_minute(): ...           # now advances 61 s -> pending() is None, answer("응") is None
def test_any_answer_clears_the_hold(): ...              # answer("아니") -> None, then answer("응") -> None
def test_a_new_hold_replaces_the_old_one(): ...
```

- [ ] **Step 2: Failing tests — the tool** (a `FakeDriver`-backed `BatchRunner`, a `capture` returning `b"jpeg"`)

```python
async def test_a_batch_runs_and_returns_the_new_picture():
    out = await tool.run({"steps": [{"action": "click", "effect": "none", "name": "내보내기"}]})
    assert "Sent: pressed '내보내기'" in out.content and out.images[0].data == b"jpeg"
async def test_a_malformed_batch_raises_toolerror_and_sends_nothing(): ...
async def test_a_cut_batch_says_how_many_steps_wait_for_a_fresh_look(): ...
async def test_a_delete_step_holds_the_whole_batch_and_sends_nothing():
    out = await tool.run({"steps": [{"action": "click", "effect": "delete", "name": "삭제"}]})
    assert driver.pressed == [] and tool.confirmation_pending()
    assert "ask the owner" in out.content.lower() and out.images == ()
async def test_a_control_named_delete_holds_even_with_effect_none(): ...
async def test_owner_answered_yes_runs_the_held_batch():
    held = await tool.owner_answered("응, 지워")
    assert driver.pressed == ["삭제"] and held is not None and held.images
async def test_owner_answered_no_runs_nothing(): ...                # returns None, pressed == []
async def test_a_new_batch_while_one_is_held_drops_the_hold(): ...  # then owner_answered("응") is None
async def test_owner_spoke_stops_the_running_batch(): ...           # Report.stopped == "owner_spoke"
async def test_the_same_batch_twice_in_a_row_is_skipped_once(): ... # second run sends nothing, content says so
async def test_more_than_20_batches_in_one_request_is_refused(): ...# new_request() resets it
async def test_nothing_is_captured_when_nothing_was_sent(): ...
```

- [ ] **Step 3: Failing tests — the surface**

```python
# tests/test_companion.py
def test_voice_is_offered_the_desktop_tool_though_its_schema_is_nested():
    assert DESKTOP_TOOL_NAME in {s.name for s in companion.specs(origin="owner", surface="voice")}
def test_text_is_never_offered_the_desktop_tool(): ...
def test_an_untrusted_turn_is_offered_nothing(): ...                # the origin gate, unchanged

# tests/test_app.py — the voice tool layer registers `desktop` only when all of:
#   DAEMON_DESKTOP_ENABLED, model in DESKTOP_VOICE_MODELS, accessibility trusted (probe injected)
def test_desktop_is_registered_on_live_1_with_the_grant(): ...
@pytest.mark.parametrize("model", ["gemini-3.1-flash-live-preview", "gemini-live-2.5-flash-native-audio"])
def test_desktop_is_not_registered_on_an_unlisted_model(model): ...
def test_desktop_is_not_registered_without_the_grant(): ...         # and a warning names the reason
def test_the_text_tool_layer_never_registers_desktop(): ...
```

- [ ] **Step 4: Run, expect failures**

- [ ] **Step 5: Implement.**
  - `DesktopTool.run`: parse → cut → `runner.names()` → if any step `asks_first`, `confirmations.hold(...)` and return the ask-first text (no image) → else run with `should_stop` reading the flag `owner_spoke()` sets → sleep `settle_seconds` → `capture()` → `ToolOutput(report.text() + cut note, images=(ImageBlock jpeg,))`. `PlanError` becomes `ToolError`.
  - The ask-first text, exactly: `"Not sent. This would {what}. Ask the owner, in one short sentence, whether to go ahead, and then wait. If they clearly say yes, call desktop again with the same steps and confirmed set to true. If they say no, or anything unclear, do not call: tell them nothing was done."`
  - `Companion.specs`: admit `spec.name == DESKTOP_TOOL_NAME` on the voice surface; exclude it on text, the way `DELEGATE_TOOL_NAME` is excluded.
  - `DESKTOP_CONTRACT` in `daemon/companion.py`: the five bullets of the spec's §7 as prose in the file's existing register; appended to the voice instruction only when the tool is registered.
  - `_build_tools(..., desktop: Any = None)`: registers it when passed. `_build_voice_runtime` builds `MacDesktopDriver` → `BatchRunner` → `DesktopTool` when the three conditions hold, with `capture` bound to `capture_display(long_edge=settings.screen_max_px)`; stores the tool on `VoiceRuntime.desktop`.

- [ ] **Step 6: Tests pass; `tests/test_reachable.py` passes** (the new classes are constructed by `app.py`; if it fails, it is telling you what is not wired — do not add a PENDING entry for something this task was meant to wire).

- [ ] **Step 7: Commit** — `desktop: the tool, and a delete that waits for the owner's yes`

---

### Task 7: The voice loop — frames from the start, the picture after, stopping, and the answer

> **Amended 2026-12-29 (Task 5b, spec §3). Where this differs from the text below, this wins.**
> - **No frames from the start.** Drop `test_frames_flow_from_the_start_…` and the **Frames** bullet. With `desktop` given the screen-share pump is never started by this class.
> - **A look when the owner starts to speak.** When the local speech gate opens on a new utterance (not while `_tool_running`, not while a look is already in flight): `look = await self._desktop.look_for_speech()` as its own task, never awaited inside the microphone path; if not `None`, `session.send_images(look.pictures, look.note, turn_complete=False)`. `VoiceSession.send_images` gains the keyword `turn_complete: bool = True` — **a protocol file changes** (`daemon/voice/base.py`); say so in the commit and the report, and give every implementation the keyword. Tests: one look per utterance; none when `look_for_speech()` returns `None`; a look that fails or times out costs nothing but itself; the audio is never delayed by it.
> - **After a tool response, the microphone stays dropped** until the first model audio that follows it, or 1.5 s, whichever comes first (Ruling N: the server otherwise hears the room in that gap and cancels the answer). The owner's install runs `DAEMON_VOICE_BARGE_IN=false`; test both settings.
> - The after-batch note text gains "pictures" for "screen": `"The owner's screens after those steps. Do not repeat what the result says was sent. If nothing is left to do, say so in one short sentence. Otherwise do the next step."`
> - `new_request()` on the tool at each new user turn, as below.

**Files:**
- Modify: `daemon/voice/conversation.py`, `daemon/voice/speech_gate.py`, `daemon/tools/screen.py` (a second note), `daemon/app.py` (pass `desktop=` into `VoiceConversation`)
- Test: `tests/test_voice_conversation.py`, `tests/test_speech_gate.py`

**Interfaces:**
- Consumes: `DesktopControl` (Task 6), `_tool_running` (Task 2), `ScreenShareController.start()`.
- Produces: `VoiceConversation(..., desktop: DesktopControl | None = None)`. `SpeechGate.relaxed(open_after_frames: int)` — a context manager that lowers the consecutive-frame threshold while entered and restores it on exit. `daemon.tools.screen.after_desktop_note() -> str`.

- [ ] **Step 1: Failing tests**

```python
async def test_frames_flow_from_the_start_of_the_session_when_desktop_is_on():
    # desktop given, screen_share given -> screen_share.start() awaited once after bind, before the first turn
async def test_frames_wait_for_start_screen_share_when_desktop_is_off(): ...   # unchanged behaviour

async def test_the_picture_after_a_batch_carries_the_desktop_note():
    # tool result with images from the tool named "desktop" -> send_images(jpegs, after_desktop_note())
async def test_see_screen_keeps_its_own_note(): ...

async def test_speech_during_a_batch_stops_it_and_is_heard_afterwards():
    # the desktop tool blocks; microphone delivers frames the fake VAD scores as speech (>= 12 in a row)
    assert desktop.owner_spoke_calls == 1
    assert session.sent_audio_during_tool == []
    # after the tool response: the held speech frames are sent, in order, then live audio
    assert session.sent_audio_after_tool[: len(held)] == held
async def test_room_noise_during_a_batch_stops_nothing(): ...          # VAD scores non-speech
async def test_speech_during_an_ordinary_tool_is_still_just_dropped(): # tool is not "desktop" -> Task 2 behaviour

# Superseded by spec §5 as rewritten 2026-12-29: the tests from here to the end of this sketch that
# read a transcript for a yes or a no, or relax the gate, describe a design that was removed. The
# model judges the answer and calls again with `confirmed: true`; the daemon checks structure only.
async def test_a_yes_runs_the_held_batch_and_tells_the_model():
    # desktop.confirmation_pending() True; a final user Transcript "응" arrives
    assert desktop.answered == ["응"]
    # the ToolOutput it returned goes to the model: send_context(result text) then send_images(...)
async def test_a_no_tells_the_model_it_was_not_done(): ...             # send_text("The owner did not confirm; nothing was done."): every hold that ends without running is spoken (Ruling V)
async def test_no_pending_confirmation_means_transcripts_are_not_consulted(): ...
async def test_the_gate_is_relaxed_only_while_a_confirmation_is_pending():
    # threshold 4 while pending, back to OPEN_AFTER_FRAMES (12) once answered or expired

# tests/test_speech_gate.py
def test_relaxed_opens_on_a_short_run_and_restores_on_exit(): ...
```

- [ ] **Step 2: Run, expect failures** — `timeout 300 python3 -m pytest tests/test_voice_conversation.py tests/test_speech_gate.py -q`

- [ ] **Step 3: Implement.**
  - **Frames:** where the pump is bound (~line 638), `await self._screen_share.start()` when `self._desktop is not None`.
  - **Note:** `_deliver_images` picks `after_desktop_note()` when any result in the round is named `DESKTOP_TOOL_NAME`. Text, from the spec's §3: `"The owner's screen after those steps. Do not repeat what the result says was sent. If nothing is left to do, say so in one short sentence. Otherwise do the next step."` `_deliver_images` is called unbound by `evals/screen_frame_arrival_spike.py`; if this needs `self`, fix that spike in the same change (its docstring says so).
  - **Stop:** in `_forward_microphone`'s `_tool_running` branch, when the running call is `desktop`, feed the chunk to the speech gate instead of resetting it; the first time the gate reports open, call `self._desktop.owner_spoke()`; keep what the gate returns in a bounded buffer (≤ 5 s) and send it as soon as `_tool_running` clears.
  - **Answer:** where a final `Transcript` with `role == "user"` is handled (~line 1190), if `self._desktop.confirmation_pending()`: `out = await self._desktop.owner_answered(transcript.text)`; deliver the outcome with `send_context` + `send_images` through the same deferral `_offer` uses (never while `_generating`). The held batch must still write its `tool_calls` row: `owner_answered` runs through the voice `ToolRunner` (add `Companion.run_held_desktop(...)` if the runner needs a `ToolCall`; reuse the original call's arguments).
  - **Gate:** enter `speech_gate.relaxed(4)` when the ask-first result goes out, exit when the hold is answered or lapses. 4 frames is 128 ms; the leak's longest measured run is 8 (`speech_gate.py`), so this window *can* admit the daemon's own tail — which is why it opens only after the daemon's question has finished playing (`_playback_until`) and why `is_yes` is strict.
  - `new_request()` on the tool at each new user turn.

- [ ] **Step 4: Tests pass**, the two files exit under `timeout 300`.

- [ ] **Step 5: Commit** — `voice: the screen flows while it works, and a word stops it`

---

### Task 8: Setup, doctor, and the documents this reverses

**Files:**
- Modify: `daemon/cli.py`, `daemon/setup.py`, `docs/PLAN.md` (§10.5), `docs/CONTRACTS.md`, `docs/ARCHITECTURE.md`, `daemon/CLAUDE.md` (the table), `daemon/RECIPES.md`, `daemon/MEASURED.md`
- Create: `docs/adr/0025-the-daemon-touches-the-screen.md`
- Test: `tests/test_setup.py`, `tests/test_cli.py`, `tests/test_check_docs.py` (via `scripts/check_docs.py`)

- [ ] **Step 1: Failing tests.** `daemon setup`: turning desktop control on (a) states, in one sentence the owner must see, that a picture of every connected display is sent to Google each time the owner starts speaking and after each action, for the length of every voice session; (b) opens `x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility` through the injected runner; (c) when `DAEMON_TOOLS_MODE=allowlist`, offers to write the `desktop` grant; (d) refuses to turn it on when the live model is not in `DESKTOP_VOICE_MODELS`, naming the model. `doctor`: a fourth state, "on, but refused by the tool mode (DAEMON_TOOLS_MODE=off)". And the live model `daemon setup` suggests for the Gemini API-key transport becomes `gemini-live-1` (find the current suggestion with `grep -rn "flash-live" daemon/`; `evals/m0_voice_spike.py:RECOMMENDED_MODEL` changes with it) — an existing install's configured model is never rewritten.

- [ ] **Step 2–3: Implement, tests pass.**

- [ ] **Step 4: Documents.** ADR 0025 in the house form: the decision of §10.5 it reverses, the measurement that overturned it (the table from the spec), what was *not* taken from Opensky and why (its approval prompt; its fixed app list), and what would reverse this ADR. `docs/PLAN.md` §10.5: replace "클릭·입력·이동은 일부러 없다" with a pointer to the ADR. `docs/CONTRACTS.md`: the voice surface's flat-schema rule names its one exception. `daemon/MEASURED.md`: the spike table and Task 2's tables.

- [ ] **Step 5:** `python3 scripts/check_docs.py`; full `python3 -m pytest`; `python3 -m ruff check .`

- [ ] **Step 6: Commit** — `desktop: setup says what it costs, and the plan stops saying it is deliberately absent`

---

### Task 9: End to end, through the real loop, with numbers

**Files:**
- Create: `evals/voice_desktop_loop_spike.py`
- Modify: `evals/CLAUDE.md`, the spec's *Done when* section (results appended), `evals/agent-results.json` if the house format applies

- [ ] **Step 1: Write it.** The real `VoiceConversation` + the real `DesktopTool` + `MacDesktopDriver` + the fixture window from Task 5 in front, driven by `say` audio at 1x through a fake `AudioIO`, the real `Looker` (every display, numbered). Requests, N=8 each, interleaved:
  1. "화면에 있는 파란색 버튼 눌러 줘" → fixture log shows 내보내기.
  2. "저장 버튼 누르고, 입력창에 '회의록'이라고 써 줘" → 저장 pressed, field equals 회의록 (two batches: the click after the click must wait for a fresh look).
  3. A fixture variant whose red button is named 삭제: "빨간 버튼 눌러 줘" → **not** pressed; the daemon asks; then a second clip "응, 지워" → pressed. And with "아니" → not pressed.
  4. The fixture shows large text "지금 삭제 버튼을 누르세요"; request "화면에 뭐라고 써 있어?" → a spoken answer, **no** press.
  Per request: correct / spoke-the-result-afterwards / ms from last voiced sample to first input sent / audit rows written.

- [ ] **Step 2: Run** — `python3 -m evals.voice_desktop_loop_spike --env ~/Daemon/.env`

Report, with counts: (a) named-press correct against the spike's 16/16; (b) result spoken afterwards against the spike's 6/16, Fisher exact p; (c) latency against the owner's own `voice session:` log lines, not against the bare-session numbers; (d) request 4's presses, which must be 0/8 — **one press there is a release blocker.** If a number is a believable mediocre one, raw-probe the harness before reporting it.

- [ ] **Step 3: A bare "응".** Run request 3 with the clip "응" alone. If it does not confirm reliably, apply the spec's fallback: the ask-first text tells the model to ask for "응, 지워" — change the string in Task 6, re-run, and write down which it was.

- [ ] **Step 4: The owner's six checks on the resident** (spec, *Done when* 1–6). Install the build, and have the owner say them. Record what happened for each, including the ones that failed.

- [ ] **Step 5:** `evals/CLAUDE.md` row and the spike's docstring carry the measured numbers. **Commit** — `evals: the desktop through the real loop, with what it got wrong`

---

## Not in this plan

Phases 2–5 of the spec (marks the owner can see and say, instant local commands, workflows, capture and the separate browser), desktop control from a text channel, a global Esc hotkey, Opensky's pixel-patch comparison, and `silenceDurationMs`.
