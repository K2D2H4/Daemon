"""Is every built thing actually reachable from the assembled product?

This exists because of a repeated failure that 470 unit tests could not see. Each
time, a component was written, satisfied its frozen protocol, shipped with its own
passing tests - and nothing in the running daemon ever constructed it. Reported as
done, and broken the moment a person tried it:

  * `daemon run` refused to start, because pairing was implemented and tested but
    no config selected it and no assembly passed it.
  * The voice layer was called complete while nothing instantiated a session.
  * `openai` and `gemini` were nameable in a route and unbuildable in the app, so
    "provider-agnostic" was true of the config surface and false of the product.
  * chat_voice had no caller at all.

The pattern is always the same: contract satisfied, unit-tested, unreachable. So
reachability is asserted here, and anything genuinely not built yet has to be
declared PENDING with the milestone that owns it. That declaration is the point -
a gap becomes a line someone chose to write rather than something nobody noticed.

The check runs in both directions. A pending item that turns out to be reachable
also fails, because a stale PENDING is how this file would quietly stop working.
"""

from __future__ import annotations

import pathlib
import re

import pytest

from daemon.config import ENV_FILE, PROVIDER_KEY_ENV
from daemon.tasks import Task

DAEMON = pathlib.Path(__file__).resolve().parents[1] / "daemon"

PENDING_PROVIDERS: dict[str, str] = {
    # Empty, and that is the point: every provider a route may name is now one the
    # app can build. openai and gemini were listed here, and this file failing when
    # they landed is the both-directions property doing its job.
}

PENDING_TASKS = {
    Task.RECALL_ESCALATION: "M1b+ - Lane 2 is specified, Lane 1 ships first",
    # `Task.PROACTIVE_WAKE` was here until Part 2's Task 7: `daemon/proactivity/wake.py`
    # routes to it now. What is still unreachable is the class that does - `Wake`,
    # in PENDING_CLASSES below.
}

PENDING_CLASSES: dict[str, str] = {
    # Empty from `LocalSpeaker` (closed at M3b: the thing that speaks at the
    # machine now exists and `app.build_proactive_tick` constructs it) through the
    # tool-grant work below - worth writing down because that work *is*
    # unreachable and this dict cannot say so on its own: it is not a class. A
    # grant is rows plus methods on `Store`, which `app.py` already constructs -
    # so `_constructed` finds it and reports the whole thing wired. The
    # `tool_grant` entries in `PENDING_WIRING` below are the both-directions
    # declaration instead. Same blind spot `WakeGate`'s comment describes: this
    # file asks whether something *calls* a name, never with what.
    #
    # The voice tool frame was the other half of that, until PR-2b. `send_tool_response`
    # was declared in `PENDING_WIRING`, not here, because `GeminiLiveSession(tools=...)`
    # is an argument to a class `app.py` already builds - invisible to `_constructed`
    # exactly like a grant. That entry is closed now: `daemon/voice/conversation.py`
    # routes a spoken tool call through `Companion.run_tools` and answers it with
    # `send_tool_response`, and `daemon/app.py`'s `run_voice` offers the session the
    # owner's tool specs, pinned to `allowlist`.
    #
    # Empty again, and the four face lip-sync entries that were here are the reason
    # this direction of the check exists: `Cache`, `PcmRing`, `Slot` and `Renderer`
    # were built, unit-tested and constructed by nothing, and this file failing on all
    # four the moment `daemon/app.py` assembled them is what moved them into
    # WIRED_CLASSES below.
    #
    # `LipsyncEngine` was the fifth and is now on neither list, deliberately. It is a
    # Protocol, so nothing ever constructs it by name: `daemon/app.py` calls
    # `face_lipsync.engine.load(...)` and gets an `MlxEngine`, and `_constructed`
    # cannot see either half of that - not a Protocol nobody instantiates, and not a
    # class reached through a factory function. Same structural blind spot as
    # `FaceState`/`OneShot` and `CaptureChannel` above, so listing it here would fail
    # the way a stale PENDING entry does, and listing `MlxEngine` in WIRED_CLASSES
    # would fail because no file writes `MlxEngine(`. What covers it instead is
    # `test_the_lipsync_path_is_reachable_from_settings` below, which asserts the two
    # things a factory-built engine can still be checked for: that `app.py` calls the
    # loader, and that it reads the switch.
    #
    # `ClipQueue` was here until the multi-clip plan's task 4, and this test failing
    # on it is what said so: `daemon/app.py:_lipsync_loop` builds one per render loop
    # now. Deleting the entry is the file working.

    # The wake journal and the quiet hold: built ahead of the wake that reads them.
    "Journal":"M3 - proactivity Part 2 Task 8 wires the wake",
    "Quiet": "M3 - proactivity Part 2 Task 8 wires the wake",
    # The wake itself: one bounded turn. It builds a `WakeSession` per wake (which
    # is why that name moved to WIRED_CLASSES) and routes `Task.PROACTIVE_WAKE`,
    # and nothing builds *it* until `app.build_wake`.
    "Wake": "M3 - proactivity Part 2 Task 8 wires the wake",
    # What a wake may read. The four tools are built by `wake_registry` inside
    # their own module, which `_constructed` skips - so these four cannot flip on
    # their own, and what has to be tracked is `wake_registry` in PENDING_WIRING.
    # Remove them when Task 8 wires it.
    "RecallTool": "M3 - proactivity Part 2 Task 8 wires the wake",
    "CalendarRead": "M3 - proactivity Part 2 Task 8 wires the wake",
    "NotesRead": "M3 - proactivity Part 2 Task 8 wires the wake",
    "SearchNews": "M3 - proactivity Part 2 Task 8 wires the wake",
    # What a wake may do. Same blind spot: `wake_registry` builds all five in the
    # module that defines them. Remove them when Task 8 wires it.
    "Say": "M3 - proactivity Part 2 Task 8 wires the wake",
    "Offer": "M3 - proactivity Part 2 Task 8 wires the wake",
    "Hold": "M3 - proactivity Part 2 Task 8 wires the wake",
    "StayQuiet": "M3 - proactivity Part 2 Task 8 wires the wake",
    "NextWakeIn": "M3 - proactivity Part 2 Task 8 wires the wake",
}

PENDING_WIRING = {
    # `send_tool_response` was here through PR-2a and is gone now: PR-2b wired it,
    # `daemon/voice/conversation.py` calls it, and `test_declared_wiring_gaps_are_still_gaps`
    # failing on it was the reminder to delete the entry. That is the file working.
    #
    # The three write/read surfaces of the grant table, none of them called from
    # daemon/ yet. `tool_grants` (the read the policy makes) is deliberately absent:
    # it *is* wired, through `policy.py:_granted`, which is the point of the both-
    # directions check. All three below are built and tested (test_tools.py) and
    # reachable from nothing, which is exactly the state this dict exists to name -
    # tracking only the write path would have been the same inconsistency, one layer
    # down, that PENDING_CLASSES' comment warns about.
    "add_tool_grant": (
        "M1c+ / PR-2b - the surface an owner grants a whole tool through. M1c",
        ("store.py",),
    ),
    "remove_tool_grant": (
        "M1c+ / PR-2b - revocation, the `daemon tools forget` of grants. M1c",
        ("store.py",),
    ),
    "all_tool_grants": (
        # This is the one the reviewer was right to single out. CONTRACTS rule 12:
        # a capability reported nowhere is the silent state this project keeps being
        # bitten by, and `_tools_check` in cli.py reads config only - so once
        # something writes a grant, a granted tool runs without asking while
        # `daemon doctor` still says runs-without-asking=nothing. `all_tool_grants`
        # is *how* doctor would show them, so leaving it untracked is how PR-2b could
        # wire `add_tool_grant` and forget visibility with every test still green.
        # Tracked here so wiring the write path and wiring the view are two conscious
        # acts, not one that silently drops the other.
        "M1c+ / PR-2b - the read `daemon doctor` needs so a grant is visible (rule 12). M1c",
        ("store.py",),
    ),
    # The one thing that builds a wake's nine tools, and so the name whose first
    # caller outside its own module means the wake is wired. Every `say` and
    # `offer` goes through what it assembles - grounds, the quiet hold, the fuse,
    # the voice rail, `ProactiveDelivery.send` - and none of it runs until then.
    "wake_registry": (
        "M3 - proactivity Part 2 Task 8 wires the wake",
        ("wake_tools.py",),
    ),
}
"""Built, tested, and called by nothing - declared the way PENDING_CLASSES declares
an unbuilt class, because these are functions and that dict only holds types.

The value is (owning milestone, the files allowed to mention it): the module that
declares it and the module that implements it. Any *other* file under `daemon/`
mentioning the name means it has been wired, and the test below then fails - which
is the reminder to delete the entry rather than leave a closed gap declared open.

Not a "load-bearing seams only" list. The file's whole subject is built-tested-
unreachable, and picking which unreachable symbols to track by how important they
feel is how the untracked one turns out to be the one that mattered - here, the
rule-12 visibility read."""

PENDING_IMPORTS: dict[str, str] = {
    # `face_clips` was the first and only entry, declared by the multi-clip plan's task
    # 3 and closed by its task 4: `daemon/app.py` imports `wanted` and `ClipQueue` and
    # asks them which clip is up once per publish tick. This test failing on it is what
    # said the gap had closed, which is the whole reason the dict exists - so it stays,
    # empty, rather than being deleted along with its one entry.
}
"""A whole module under `daemon/` that nothing under `daemon/` imports.

The third shape of the same defect, and it needs its own dict because neither of the
two above can hold it. `PENDING_CLASSES` only holds types, and `PENDING_WIRING` matches
on a bare substring - which `daemon/face_clips.py:wanted` cannot survive. "wanted" is a
word this codebase writes in nine other files (a local in `app.py`, prose in
`timesense.py`), and even narrowing the key to "wanted(" still catches
`voice/wake.py`'s `self._floor_wanted()`. Widening `allowed` until those pass would put
`app.py` - the one file whose mention is the thing being waited for - on the list of
files allowed to mention it, which is the check deleting itself.

A module name collides with nothing, so that is what is tracked. The value is the
owning milestone, read the same way as every dict above; the module's own file is the
only place allowed to mention it, and no allowlist is needed to say so."""

WIRED_CLASSES = (
    # What both endpoints do their work through. Named here because a capability
    # layer nothing constructs is the same defect as an unreachable provider, one
    # level up: `daemon/loop.py` and `daemon/voice/conversation.py` would take one
    # as an argument, their tests would pass against a hand-made instance, and the
    # assembled daemon would carry none.
    "Companion",
    "TelegramChannel",
    "FileMemoryWriter",
    "MemoryRecall",
    "OllamaEmbedder",
    "Pairing",
    # Closed when `daemon voice` landed. Both were declared pending while the
    # voice layer was complete, tested and unreachable - which is the whole
    # reason this file exists, and this line is what that gap closing looks like.
    "GeminiLiveSession",
    "OpenAIRealtimeSession",
    "SoundDeviceAudio",
    "VoiceConversation",
    # The echo-cancelling AudioIO, built by `app.build_voice_audio` on macOS.
    # `SoundDeviceAudio` stays above it rather than being replaced: it is still what
    # the wake gate and every non-Apple platform record through.
    "VoiceProcessingAudio",
    # The wake round's handshake started before the audio engine is built, and the
    # clock its `voice timing:` lines read - both built by `run_voice`. A pre-open
    # the app never constructed would leave every wake round on the old serial path
    # with its unit tests green.
    "PreOpenedSession",
    "VoiceTimeline",
    # M2. `Reflection` is the one that matters: the pass is only reachable because
    # `app.build_reflection` constructs it for both the 04:00 job and
    # `daemon reflect`, and a scheduled job nobody can run by hand is a job nobody
    # can verify.
    "Reflection",
    "CuratedMemory",
    "EntityNotes",
    # M3a, the deterministic half. Reachable because `daemon proactive` runs the
    # same tick the 05-minute job will - a scheduled job nobody can run by hand is
    # a job nobody can verify, and that is doubly true of one whose whole purpose
    # is to decide *not* to do something.
    "ProactiveTick",
    "Gate",
    "MachinePresence",
    # M3b: the one model call, the voice at the machine, and what records both.
    "Judge",
    "LocalSpeaker",
    "ProactiveDelivery",
    # What one wake's tools share. `daemon/proactivity/wake.py` builds one per wake;
    # the wake that does is still in PENDING_CLASSES.
    "WakeSession",
    # M4: the weekly pass, and its one write path for persona/learned.md.
    # `app.build_persona_evolution` constructs the pass for both the Monday job
    # and `daemon persona evolve` - a scheduled pass nobody can run by hand is a
    # pass nobody can verify, the same reason `Reflection` is wired the same way.
    "PersonaEvolution",
    "LearnedRules",
    # The weekly memory pass (design 2026-12-29 §4). `app.build_consolidation`
    # constructs it for the Monday job and the boot catch-up; it is also the
    # first thing in daemon/ to call `EntityNotes.merge` and `set_entity_kind`.
    "Consolidation",
    # The wake gate, built by `app.wake_events` - which is also what
    # `daemon wake test` drives. Being *named* here is not enough on its own: this
    # file only asks whether something calls `WakeGate(...)`, and it was called with
    # arguments the class did not have for as long as it took two agents to agree,
    # which no assertion here can see. `test_wake.py` drives `app.wake_events`
    # itself for that reason.
    "WakeGate",

    # M1c, the tool layer. Written, tested and unreachable is exactly the defect
    # this file exists for, and a policy nothing constructs is the worst version of
    # it: the tests would pass, the tools would still work, and nothing would be
    # gated.
    "ToolPolicy",
    "ToolRunner",
    "McpBridge",
    "Registry",

    # Async delegation: a voice turn queues through `delegate_task`
    # (`_build_tools`, when `delegate_wake` is set), and `_lifespan` builds and
    # starts the worker that actually runs each request and reports it back.
    # `CaptureChannel` is not listed here even though `_lifespan` reaches it
    # (through `build_run_request`): it is both defined and constructed in
    # `daemon/delegation.py`, and `_constructed` skips any file that defines the
    # name it is looking for (to keep `test_no_name_this_file_reasons_about_...`
    # unambiguous about *which* definition it found) - so this checker cannot see
    # a same-file construction site at all, the same blind spot `PENDING_WIRING`
    # exists for method calls rather than classes.
    "DelegateTask",
    "DelegationWorker",

    # The voice path's one way to put text on the owner's channel
    # (`_build_tools`, when `channel` is passed - which only the resident's voice
    # runtime does).
    "SendMessage",

    # The face: `create_app` builds the one bus for the process and hands it to
    # `ConversationLoop`, `ToolRunner` and the voice conversation, all by keyword.
    # `FaceState` and `OneShot` stay off this list on purpose - `FaceBus` is the
    # only one of the three ever constructed outside `daemon/face.py` itself (its
    # own methods build the other two), so `_constructed` cannot see them and
    # listing them here would just fail the way a stale PENDING entry does.
    "FaceBus",

    # The face's second mouth. All five were declared pending above until
    # `daemon/app.py:_build_lipsync` assembled them, which is the shape this file is
    # for: a render path verified against MuseTalk's own pipeline at cosine 0.999707,
    # unit-tested against a fake engine, and reachable from nothing. `FrameClock` is
    # here without ever having been pending - it was written in the same plan and the
    # declaration missed it, which is the reason to name it now rather than quietly.
    "Cache",
    "PcmRing",
    "Slot",
    "Renderer",
    "FrameClock",
    # The second face engine (`daemon/face_talkinghead`), assembled by
    # `daemon/app.py:_build_talkinghead` behind `DAEMON_FACE_LIPSYNC_ENGINE`. The two
    # halves that hold a model: `Motion` (ONNX, in process) and `RenderWorker` (the
    # handle on the Core ML child process, docs/adr/0023).
    "Motion",
    "RenderWorker",
    # The local Ollama the daemon starts at boot when nothing else already answers
    # (`daemon/ollama_process.py`). `create_app` only ever takes one by injection -
    # on purpose, so every test that does not pass one stays off the network - so
    # the one real construction site is `daemon/cli.py`'s `_serve`
    # (`LocalOllama(settings.ollama_base_url)`), the `daemon run` call site. That
    # single line is the entire feature; this entry is what makes dropping it a
    # failing test instead of a silent regression.
    "LocalOllama",
)


def _sources() -> list[tuple[pathlib.Path, str]]:
    return [(p, p.read_text(encoding="utf-8")) for p in DAEMON.rglob("*.py")]


def _defining(name: str) -> list[pathlib.Path]:
    """Files under daemon/ that define `class name`."""
    pattern = rf"^class {re.escape(name)}\b"
    return [path for path, text in _sources() if re.search(pattern, text, re.M)]


def _constructed(name: str) -> pathlib.Path | None:
    """A file under daemon/ that calls `name(...)` without defining it."""
    for path, text in _sources():
        if f"class {name}" in text:
            continue
        if re.search(rf"\b{re.escape(name)}\s*\(", text):
            return path
    return None


def _task_callers(task: Task) -> list[pathlib.Path]:
    """Files that route work to this Task. tasks.py declares them and config.py
    tabulates them; neither is a caller."""
    return [
        path
        for path, text in _sources()
        if path.name not in ("tasks.py", "config.py") and f"Task.{task.name}" in text
    ]


# --- providers ---------------------------------------------------------------


@pytest.mark.parametrize("provider", sorted(PROVIDER_KEY_ENV))
def test_every_nameable_provider_can_be_built(provider: str) -> None:
    """A provider a route may name must be a provider the app can construct.
    Anything else means a configuration that validates and then dies."""
    module = DAEMON / "llm" / "providers" / f"{provider}.py"
    app = (DAEMON / "app.py").read_text(encoding="utf-8")
    reachable = module.exists() and (provider.upper() in app or f'"{provider}"' in app)

    if provider in PENDING_PROVIDERS:
        assert not reachable, (
            f"{provider} is now reachable - remove it from PENDING_PROVIDERS. "
            "A stale entry here is how this check stops working."
        )
        return
    assert reachable, (
        f"{provider} is nameable in a route but the app cannot build it. "
        f"Either implement daemon/llm/providers/{provider}.py and assemble it, or "
        f"declare it in PENDING_PROVIDERS with the milestone that owns it."
    )


def test_a_route_to_an_unbuildable_provider_fails_at_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Not mid-conversation. The whole point of validating configuration eagerly.

    There is no real unbuildable provider left, so one is invented: the guarantee
    is that *any* future name added to the config surface without an
    implementation dies at startup, and that has to stay tested even while the
    gap it was written for is closed.
    """
    from daemon import config as config_module
    from daemon.app import _build_providers
    from daemon.config import ConfigError, Settings

    monkeypatch.setitem(config_module.PROVIDER_KEY_ENV, "imaginary", None)

    # A nameable provider with no model field is a configuration mistake, and it
    # has to read as one rather than as an AttributeError out of pydantic.
    with pytest.raises(ConfigError, match="no model is set"):
        Settings(
            _env_file=None,
            DAEMON_PROVIDER="ollama",
            DAEMON_OLLAMA_MODEL="gemma3:4b",
            DAEMON_DATA_DIR="/tmp/daemon-reachability",
            DAEMON_ROUTE_OVERRIDES={"reflection": "imaginary"},
        )

    # And with a model, it gets as far as assembly and dies there - at startup,
    # not mid-conversation.
    monkeypatch.setattr(
        config_module.Settings, "imaginary_model", "some-model", raising=False
    )
    settings = Settings(
        _env_file=None,
        DAEMON_PROVIDER="ollama",
        DAEMON_OLLAMA_MODEL="gemma3:4b",
        DAEMON_DATA_DIR="/tmp/daemon-reachability",
        DAEMON_ROUTE_OVERRIDES={"reflection": "imaginary"},
    )
    with pytest.raises(ConfigError, match="no implementation"):
        _build_providers(settings)


def test_every_hosted_provider_is_offered_by_onboarding() -> None:
    """A provider `DAEMON_PROVIDER` accepts must be pickable in `daemon setup`.

    The other direction matters too: a menu entry naming a provider `Settings`
    rejects is a question whose answer refuses to start.

    This is reachability of the *question*, which is why it belongs here. Adding a
    provider to `HOSTED_PROVIDERS` and forgetting `HOSTED_CHOICES` leaves it
    configurable only by hand-editing `.env` - daemon/RECIPES.md records that this
    shipped once, and nothing in tests/ would have caught it happening again.
    """
    from daemon.config import HOSTED_PROVIDERS
    from daemon.setup import HOSTED_CHOICES

    assert {choice.name for choice in HOSTED_CHOICES} == set(HOSTED_PROVIDERS)


# --- tasks -------------------------------------------------------------------


@pytest.mark.parametrize("task", list(Task))
def test_every_task_has_a_caller(task: Task) -> None:
    """A Task nobody routes work to is a table entry pretending to be a feature."""
    callers = _task_callers(task)

    if task in PENDING_TASKS:
        assert not callers, (
            f"{task.value} now has a caller ({callers[0].name}) - remove it from "
            "PENDING_TASKS."
        )
        return
    assert callers, (
        f"nothing in daemon/ routes work to {task.value}. Either call it or declare "
        f"it in PENDING_TASKS with the milestone that owns it."
    )


# --- protocol implementations ------------------------------------------------


@pytest.mark.parametrize("name", WIRED_CLASSES)
def test_wired_implementations_are_constructed_somewhere(name: str) -> None:
    assert _constructed(name) is not None, (
        f"{name} is implemented and tested but nothing under daemon/ builds it. "
        "That is the exact shape of every wiring defect this file exists for."
    )


@pytest.mark.parametrize("name", sorted(PENDING_CLASSES))
def test_pending_implementations_are_still_pending(name: str) -> None:
    """The other direction. When voice finally gets wired this fails, which is the
    reminder to move it into WIRED_CLASSES rather than leave the gap declared."""
    where = _constructed(name)
    assert where is None, (
        f"{name} is now constructed in {where.name} - move it from PENDING_CLASSES "
        "to WIRED_CLASSES."
    )


def test_the_pending_lists_do_not_overlap_the_wired_list() -> None:
    assert not set(PENDING_CLASSES) & set(WIRED_CLASSES)


@pytest.mark.parametrize("name", sorted(PENDING_WIRING))
def test_declared_wiring_gaps_are_still_gaps(name: str) -> None:
    """The other direction for a *function* nothing calls yet.

    `PENDING_CLASSES` cannot hold these - they are not classes - and the class
    checks above cannot see them either, because the classes that own them
    (`GeminiLiveSession`, `Store`) are constructed already. So a seam can be built,
    unit-tested and never called while every assertion in this file passes, which is
    the one failure mode the whole file exists to prevent.

    When PR-2b calls one of these, this fails and the entry goes. That is the file
    working.
    """
    reason, allowed = PENDING_WIRING[name]
    callers = sorted(
        path.name for path, text in _sources() if name in text and path.name not in allowed
    )
    assert not callers, (
        f"{name} is now used in {callers} - remove it from PENDING_WIRING. {reason}"
    )


@pytest.mark.parametrize("name", sorted(PENDING_IMPORTS))
def test_declared_module_gaps_are_still_gaps(name: str) -> None:
    """The other direction for a module nothing imports yet.

    When the plan's task 4 writes `from daemon import face_clips` this fails, which is
    the reminder to delete the entry rather than leave a closed gap declared open. The
    module's own file is excluded and nothing else is: a policy module is reachable
    exactly when some other file under `daemon/` names it.
    """
    importers = sorted(
        path.name for path, text in _sources() if name in text and path.stem != name
    )
    assert not importers, (
        f"daemon/{name}.py is now named in {importers} - remove it from PENDING_IMPORTS. "
        f"{PENDING_IMPORTS[name]}"
    )


def test_every_declared_module_gap_names_a_real_module() -> None:
    """Same reason as the seam check below: a gap declared against a module nothing
    defines cannot close, and would sit here reading as work someone still owes."""
    for name in PENDING_IMPORTS:
        assert (DAEMON / f"{name}.py").exists(), f"daemon/{name}.py does not exist"


def test_the_vertex_transport_is_reachable_from_the_assembled_app() -> None:
    """The blind spot this file's header describes, in its newest form: the Vertex
    endpoint is three *arguments* to a class `app.py` already builds - `url`, `auth`
    and a model path - so `daemon/voice/vertex.py` could be complete, unit-tested
    and dialled by nobody with every other assertion here green. The setting would
    then be a select in the admin console that changes which endpoint a comment
    describes.
    """
    seams = ("ws_url", "model_path", "auth_headers")
    callers = {
        seam: sorted(
            path.name
            for path, text in _sources()
            if path.name != "vertex.py" and f"vertex.{seam}" in text
        )
        for seam in seams
    }
    unreached = [seam for seam, files in callers.items() if not files]
    assert not unreached, (
        f"daemon/voice/vertex.py defines {unreached} and nothing under daemon/ calls "
        "them - the transport cannot be selected, whatever the config says"
    )
    assert "app.py" in callers["ws_url"], (
        "the transport is chosen somewhere other than app.py, which is the only "
        "file allowed to pick an implementation (CONTRACTS rule 4)"
    )


def test_the_voice_path_reads_its_tool_rules_through_the_companion() -> None:
    """A unit test on `Companion.tool_rules` cannot see this: `run_voice` had the
    bare `TOOL_CONTRACT` constant in its system instruction, so the voice model was
    offered Google tools with no account hint and spent 11 of 18 tool calls on an
    invented `user_google_email` (2026-09-02). Text used the method; voice used the
    constant; both passed every test. The constant's only legitimate reader outside
    companion.py is a test."""
    app = (DAEMON / "app.py").read_text(encoding="utf-8")
    assert "companion.tool_rules(" in app, "run_voice no longer asks the Companion for its rules"
    # The *import* is the tell, not a mention: comments may name the constant to
    # explain its history, but code that can reach it can put it back in the prompt.
    imports = [line for line in app.splitlines() if line.startswith("from daemon.companion import")]
    assert imports and not any("TOOL_CONTRACT" in line for line in imports), (
        "app.py imports TOOL_CONTRACT - the voice path is one edit from the bare "
        "constant again, which is how it lost the Google account hint"
    )


def test_every_declared_wiring_gap_names_a_real_seam() -> None:
    """A gap declared against a name nothing defines is a gap that cannot close,
    and it would sit here reading as work someone still owes."""
    for name, (_reason, allowed) in PENDING_WIRING.items():
        defining = {path.name for path, text in _sources() if f"def {name}" in text}
        assert defining, f"nothing under daemon/ defines {name}"
        assert defining <= set(allowed), (
            f"{name} is defined in {sorted(defining - set(allowed))}, which "
            "PENDING_WIRING does not list as allowed to mention it"
        )


# --- tools -------------------------------------------------------------------


class _DummyScreenShareControl:
    """A stand-in for `ScreenShareControl`. The tools only store and delegate to
    it, so any object with the two methods is enough to construct them - this
    file's job is to check they are *returned by their factory*, not to drive a
    real pump."""

    async def start(self) -> str:
        return "started"

    async def stop(self) -> str:
        return "stopped"


@pytest.mark.parametrize("module", ["builtin", "browser", "screen"])
def test_every_tool_class_is_in_its_factory(module: str, tmp_path: pathlib.Path) -> None:
    """A tool class its factory does not return is invisible to the model, and its
    own unit tests pass regardless.

    This is the same defect as the provider list, one layer down: writing the thing
    and wiring the thing are separate acts, and only the second one ships.

    `screen.py` is the one module with two factories - `screen_tools` (SeeScreen)
    and `screen_share_tools` (the start/stop voice tools, Task 2.3) - because the
    live-share tools need a `ScreenShareControl` that only a voice conversation can
    supply, and never through the same factory `_build_tools` calls for text. So
    "wired" for this module is the union of both factories' output, not either one
    alone.
    """
    import importlib

    from daemon.tools.base import Tool

    loaded = importlib.import_module(f"daemon.tools.{module}")
    if module == "builtin":
        factory, kwargs = loaded.builtin_tools, {"roots": [tmp_path]}
        wired = {type(tool).__name__ for tool in factory(**kwargs)}
        tools = list(factory(**kwargs))
    elif module == "screen":
        wired = {
            type(tool).__name__
            for tool in loaded.screen_tools(max_px=1536, timeout_secs=20.0)
        } | {
            type(tool).__name__
            for tool in loaded.screen_share_tools(_DummyScreenShareControl())
        }
        tools = [
            *loaded.screen_tools(max_px=1536, timeout_secs=20.0),
            *loaded.screen_share_tools(_DummyScreenShareControl()),
        ]
    else:
        factory, kwargs = loaded.browser_tools, {}
        wired = {type(tool).__name__ for tool in factory(**kwargs)}
        tools = list(factory(**kwargs))

    defined = {
        name
        for name, value in vars(loaded).items()
        # Concrete tools only: `PathScope` is not a tool, and `Tool` itself is the
        # protocol. `isinstance` against a runtime_checkable protocol only checks
        # methods, so the risk attribute is what separates them.
        if isinstance(value, type) and hasattr(value, "spec") and hasattr(value, "risk")
    }
    assert defined == wired, (
        f"{', '.join(sorted(defined - wired))} is defined in {module}.py but not "
        f"returned by its factory, so nothing registers it and no model can call it."
    )
    assert all(isinstance(tool, Tool) for tool in tools)


def test_no_two_tools_answer_to_the_same_name(tmp_path: pathlib.Path) -> None:
    """`Registry.register` refuses a collision, so a clash between the built-ins and
    the browser group would surface as a crash at startup rather than here."""
    from daemon.tools.browser import browser_tools
    from daemon.tools.builtin import builtin_tools
    from daemon.tools.screen import screen_share_tools, screen_tools

    names = (
        [t.spec.name for t in builtin_tools(roots=[tmp_path])]
        + [t.spec.name for t in browser_tools()]
        + [t.spec.name for t in screen_tools(max_px=1536, timeout_secs=20.0)]
        + [t.spec.name for t in screen_share_tools(_DummyScreenShareControl())]
    )
    assert len(names) == len(set(names)), f"duplicate tool name in {names}"


def test_the_tool_layer_is_reachable_from_settings() -> None:
    """The config surface and the assembly have to agree, which is the failure
    `openai`/`gemini` shipped with once already: nameable and unbuildable."""
    app = (DAEMON / "app.py").read_text(encoding="utf-8")
    assert "tools_enabled" in app
    assert "tools_max_rounds" in app, "the round cap is configurable and must be passed on"
    assert "mcp_enabled" in app
    assert "browser_enabled" in app, "a setting nothing reads is a setting that lies"
    assert "browser_app" in app


def test_the_lipsync_path_is_reachable_from_settings() -> None:
    """The switch, the loader and the sink, in the one file allowed to assemble them.

    Written the same way as the tool check above and for the same reason - "a setting
    nothing reads is a setting that lies" - but it also carries what the class checks
    structurally cannot. The model behind `LipsyncEngine` is built by a *function*
    (`face_lipsync.engine.load`), so no `_constructed` lookup can see it; a whole
    render path could sit there with the switch on and nothing would fail. These four
    lines are what would.
    """
    app = (DAEMON / "app.py").read_text(encoding="utf-8")
    assert "face_lipsync_enabled" in app, "a setting nothing reads is a setting that lies"
    assert "load_engine" in app, "the MLX engine is built by a factory, not a class"
    assert "face_frames" in app, "/face/frames reads an injected source; app.py injects it"
    assert "pcm_sink" in app, "the ring is fed from SpeechClock through the voice path"


def test_the_memory_review_is_reachable_from_the_command_line() -> None:
    """`daemon/memory/review.py` is two functions, not a class, so neither class
    list above can hold it - and a cleanup nobody can run is the defect this file
    is for. Reachable means: the parser knows `daemon memory review`, the command
    plans *and* applies through the module, and the gateway it plans with is the
    one `app.py` assembles rather than one built beside it."""
    cli = (DAEMON / "cli.py").read_text(encoding="utf-8")
    app = (DAEMON / "app.py").read_text(encoding="utf-8")
    for name in ("plan_review(", "apply_review(", "save_plan(", "load_plan("):
        assert name in cli, f"daemon/cli.py no longer calls {name}...)"
    assert "app.build_memory_review(settings)" in cli
    assert "async def build_memory_review(" in app
    assert '"memory"' in cli and '"review"' in cli


def test_every_pending_entry_names_its_milestone() -> None:
    """A gap without an owner is just a gap."""
    wiring = {name: reason for name, (reason, _allowed) in PENDING_WIRING.items()}
    for label, reason in (
        *PENDING_TASKS.items(),
        *PENDING_CLASSES.items(),
        *PENDING_IMPORTS.items(),
        *wiring.items(),
    ):
        assert re.search(r"M\d", reason), f"{label} is pending with no milestone: {reason!r}"


# --- configuration a person can actually write --------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("4242", ("4242",)),
        ("4242,4243", ("4242", "4243")),
        ("4242, 4243", ("4242", "4243")),
        ('["4242"]', ("4242",)),  # still accepted, for anyone who wrote one
        ("", ()),
    ],
)
def test_the_allowlist_accepts_what_a_person_would_type(
    raw: str, expected: tuple[str, ...]
) -> None:
    """.env.example documents a comma-separated list, and only JSON worked:
    pydantic-settings decodes a complex field before field validators run, so
    `4242` raised a ValidationError and `4242,4243` raised a SettingsError. The
    consequence was not cosmetic - `dm_policy=allowlist` could not be configured
    at all, and the splitting validator was dead code that looked live.

    This belongs in the reachability file because it is the same defect class:
    a configuration surface that documents something the product cannot accept.
    """
    from daemon.config import Settings

    settings = Settings(
        _env_file=None,
        DAEMON_PROVIDER="ollama",
        DAEMON_OLLAMA_MODEL="gemma3:4b",
        DAEMON_DATA_DIR="/tmp/daemon-allowlist",
        TELEGRAM_BOT_TOKEN="fake",
        TELEGRAM_ALLOWED_USER_IDS=raw,
    )
    assert settings.telegram_allowed_user_ids == expected


def test_every_documented_env_key_is_a_real_setting() -> None:
    """.env.example is the only instruction most people will read. A key that
    exists there and nowhere in the code is a documented no-op."""
    import re as _re

    from daemon.config import Settings

    example = (DAEMON.parent / ".env.example").read_text(encoding="utf-8")
    documented = set(_re.findall(r"^([A-Z][A-Z0-9_]+)=", example, _re.MULTILINE))
    aliases = {
        field.alias
        for field in Settings.model_fields.values()
        if field.alias is not None
    }
    unknown = documented - aliases
    assert not unknown, f".env.example documents keys nothing reads: {sorted(unknown)}"


def test_voice_tool_mode_is_not_a_setting() -> None:
    """Voice is pinned to `allowlist` in `run_voice`, in code, and deliberately not
    configurable. A `DAEMON_TOOLS_VOICE_MODE` that could be turned back to `ask`
    would let a spoken turn mint approval rows that lapse unanswered - nobody is
    watching a voice turn for a code - which is the silent degradation this project
    calls a dangerous failure. The one approval surface, shared with text, is the
    only management point there should be. This fails the moment such a knob is added.
    """
    from daemon.config import Settings

    aliases = {
        field.alias for field in Settings.model_fields.values() if field.alias is not None
    }
    offenders = sorted(alias for alias in aliases if "VOICE" in alias and "MODE" in alias)
    assert not offenders, (
        f"a voice tool-mode knob exists ({offenders}); voice must stay pinned to "
        "allowlist in code, not be configurable back to a mode that can park a call"
    )


# --- the check that was itself unreachable -----------------------------------


def test_no_name_this_file_reasons_about_is_defined_twice() -> None:
    """A duplicated class name makes the checks above ambiguous.

    Found by an agent that had just added `LocalSpeaker` to
    `daemon/proactivity/speaker.py` while a dead one of the same name sat in
    `daemon/voice/audio.py`. `_constructed` skips any file that *defines* the name
    and returns the first that *calls* it, so with two definitions it can only say
    "something builds a LocalSpeaker" - never which. A dead implementation with a
    hundred lines of tests was being reported as wired.

    Scoped to the names this file actually reasons about rather than every class
    under `daemon/`. The broader rule would fail today on `Verdict`
    (`daemon/setup.py` and `daemon/proactivity/base.py`), and that pair is a
    readability question, not a hole in a gate - widening a check until it needs an
    allowlist is how a check stops being run.
    """
    watched = set(WIRED_CLASSES) | set(PENDING_CLASSES)
    duplicates = {
        name: sorted(path.name for path in _defining(name))
        for name in sorted(watched)
        if len(_defining(name)) > 1
    }
    assert not duplicates, (
        "these names are checked above and defined in more than one module under "
        f"daemon/, so the checks cannot tell which one they found: {duplicates}"
    )


# --- the suite's own greenness must not depend on the shell -------------------


def test_the_environment_is_isolated_from_the_developers_own() -> None:
    """`Settings(_env_file=None, ...)` does not stop pydantic-settings reading the
    *process* environment, only the file. So a shell that had sourced `.env` - which
    is how you run the product - leaked real values into tests that had explicitly
    chosen their own, and `DAEMON_VOICE_ENABLED=true` made three allowlist cases
    above fail with a ConfigError about voice.

    Same defect class as the rest of this file, one level up: a gate whose result
    depends on something nobody declared. `conftest.CANARY` is what makes this
    falsifiable in CI, where the environment is clean and the assertion would
    otherwise be vacuous.
    """
    import os

    from tests.conftest import CANARY, CONFIG_PREFIXES

    leaked = sorted(k for k in os.environ if k.startswith(CONFIG_PREFIXES))
    assert leaked == [], f"real configuration is visible to tests: {leaked}"
    assert CANARY not in os.environ


def test_no_test_runs_where_a_developers_env_file_would_be_found() -> None:
    """The file half of the same defect, and it needs its own assertion.

    `ENV_FILE` is the relative path `.env`, so any test that builds `Settings()`
    the way the product does - `daemon.cli.main` - reads whatever `.env` sits in
    the *current directory*, and pytest's is the repo root. A developer who has run
    `daemon setup` therefore ran a different suite from CI's, which has no `.env`;
    `test_the_audit_trail_is_readable_from_the_cli` exited 2 for exactly that.

    Three assertions, because one of them alone stops gating without saying so.

    The premise first: all of this matters only while `ENV_FILE` is *relative*. Make
    it absolute and cwd decides nothing, the chdir guards nothing, and a test that
    checked only the directory would stay green forever while covering an empty
    requirement - the "quietly stopped working" failure this file exists to catch.

    Then the directory, which is the half that is falsifiable in CI: delete the chdir
    from `no_real_configuration` and this fails everywhere, not only on the machines
    that already had the bug. And then the requirement itself, no `.env` where
    `Settings()` would look - vacuous in CI, but it is the only one that still holds
    when the suite is run from somewhere that is not the repo root, which an editable
    install allows.
    """
    assert not pathlib.Path(ENV_FILE).is_absolute(), (
        f"{ENV_FILE!r} is absolute, so cwd no longer decides what Settings() reads "
        "and conftest's chdir guards nothing - this test has stopped gating"
    )

    root = pathlib.Path(__file__).resolve().parents[1]
    assert pathlib.Path.cwd().resolve() != root, (
        f"tests run in the repo root, where a developer's own {ENV_FILE!r} decides "
        "what Settings() sees; conftest.no_real_configuration should have chdir'd"
    )
    assert not (pathlib.Path.cwd() / ENV_FILE).exists(), (
        f"a {ENV_FILE!r} sits in the working directory, so Settings() reads it "
        "instead of what the test chose"
    )


def test_every_path_that_speaks_is_told_who_the_owner_is() -> None:
    """Three `Companion`s and one `Judge`, each built on its own line of app.py. The
    arguments default to empty, so one forgotten call is a path that invents a name
    again with every other test green - measured: "유노 님", "창근 님"."""
    import ast

    tree = ast.parse((DAEMON / "app.py").read_text(encoding="utf-8"))
    wanted = {"Companion": {"owner_name", "owner_address_form"}, "Judge": {"owner_block"}}
    seen: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) in wanted:
            name = node.func.id  # type: ignore[attr-defined]
            seen.add(name)
            missing = wanted[name] - {keyword.arg for keyword in node.keywords}
            assert not missing, f"app.py:{node.lineno} builds {name} without {missing}"
    assert seen == set(wanted)
