# daemon/ — recipes

How to add the things this package is extended with. Each one names the step that
was actually missed the time it shipped broken; orientation is in
[CLAUDE.md](CLAUDE.md), the binding rules are in
[docs/CONTRACTS.md](../docs/CONTRACTS.md).

**A new LLM provider.** Implement `Provider` in `daemon/llm/base.py` under `daemon/llm/providers/`, name
it in `HOSTED_PROVIDERS`, build it in `daemon/app.py`, offer it in `daemon/setup.py`. Missing the last two shipped once.
**A vendor is not always a provider.** Qwen, Kimi, DeepSeek and OpenRouter all speak Chat Completions,
so they share `openai_compatible` and differ by `DAEMON_OPENAI_COMPATIBLE_BASE_URL`. Reach for a new
module only when the *protocol* is new; a new address is configuration.

**A new channel.** Implement `Channel` in `daemon/channels/base.py`; the `Cursor` it needs is already
`daemon.memory.store.Store`. **Don't** invent a second allowlist — `daemon/channels/pairing.py` owns who the owner is.

**A new tool.** Implement `Tool` in `daemon/tools/base.py` (`spec`, `risk`, `preview`, `run`) and
register it in `app._build_tools` — the `Registry` is built there, so a tool nobody registers is
the unreachable-implementation defect again. Two of those four members are what the runner leans
on: `risk` is `'safe'` only if the call is read-only, local, and has no effect the owner would want
to be asked about (**unsure means `'guarded'`**), and `preview` returns one line carrying *this
call's* specifics — the command, the path — because it is what the approval message shows and what
the `tool_calls` row records. Declare `brings_outside_content` as well: True if what comes back can hold words that are not the
owner's, and a command after it then waits for their yes (`tools/command_gate.py`). If only some
results do, declare False and return `ToolOutput(..., brings_outside_content=True)` for those.
`desktop` shows the screens and declares False: the owner's decision, not a pattern to copy (ADR 0025).
A tool that can start a program also needs `asks_after_outside_content(arguments)` and a `confirmed` argument.
**Do not decide anything about permission inside the tool**:
`tools/policy.py` owns that, makes no model calls, and its origin gate refuses every call on a turn
that is not the owner's in every mode, `full` included. And per CONTRACTS 13, never build code from
data — the script is a constant, the values travel as `argv`. Two wrinkles screen introduced: a tool
that produces an image returns `ToolOutput(content, images)` instead of a bare `str` — `tools/runner.py`
normalises either into `ToolResult.images`, which `loop.py` carries onto its own turn — and a
session-scoped tool that needs a live collaborator (the screen-share pair need a `VoiceSession`) is
registered through a keyword-only param on `app._build_tools` (`screen_share=...`) that only
`run_voice` passes; the global text registry passes none, so it never offers that tool at all.
**Give it a flat schema if voice should have it.** `Companion.specs` drops a nested one from a voice
session without a word, and the model then explains convincingly why it cannot do the thing.
`desktop` is the only exception ([ADR 0026](../docs/adr/0026-the-daemon-touches-the-screen.md)).

**A live model for `desktop`.** Run `python3 -m evals.voice_desktop_control_spike` with
`--models api_key --api-model <id>` and read two arms: `nested` (does it fill the tool in)
and `flat-xy` (does it click where it says). Only then add the id to `DESKTOP_VOICE_MODELS` in `daemon/config.py`. If a
declaration with no `behavior` means `NON_BLOCKING` on it, it belongs in `ASYNC_BY_DEFAULT_MODELS` in
`daemon/voice/gemini_live.py` too: the voice loop is built on calls that block.

**A new background job.** Register it on the scheduler in `daemon/app.py`'s lifespan
and copy the reflection job or the proactivity tick: `timezone=None` to fire on *local*
time, `max_instances=1` + `coalesce=True` so a slow run cannot stack, a top-level
`except` in the tick because a raising job is logged once and the schedule then reads
healthy forever, and **a CLI command running the same object** — nobody is awake at
04:00 to read a log. Register it only when its switch is on — an absent job is a clearer
"off" than a disabled one — and give polling a floor; see the last bullet. And if it is a
local-time cron doing work that must not simply be skipped, add a **boot-time catch-up**:
a machine that is off at that hour never fires it and cron does not backfill, so the same
tick is run once from the lifespan at startup (reflection and persona do this — a shared
`asyncio.Lock` keeps boot and cron from double-processing a day, and each pass's own
idempotency marker makes a boot with nothing pending a zero-cost no-op).

**Anything a model writes into a path, a score or a date.** Reflection's output names files, scales
the recall score and can retire a fact the user stated, so `daemon/reflection.py` clamps every number,
narrows keys to a fixed charset, and checks names with `entities.safe_name` **and** a boundary on the
resolved path — a blocklist is not exhaustive. Date records by the day they are *about*.

**Changing the wake** (`DAEMON_PROACTIVE_MODE=wake`, [ADR 0024](../docs/adr/0024-she-wakes-and-decides.md)).
The prompt is `WAKE_SYSTEM` in `daemon/proactivity/wake.py`; the tools are in
`daemon/proactivity/wake_tools.py` and must also be named in `daemon/tools/policy.py`'s `WAKE_TOOLS`,
which is CONTRACTS 10's list - a tool that takes a URL, a recipient or a path outside the notes root
cannot join it; the rails are `daemon/proactivity/rails.py`. **Run `evals/proactive_replay.py`
before and after any prompt or persona change** (`python3 -m evals.proactive_replay --source <data>
--day YYYY-MM-DD --search`, several runs each) and read what she would have said: one line of that
prompt was the difference between 0 messages and 6 of 6 replays.

**A new `Task`.** `daemon/tasks.py` is the routing key: add it to all three presets in
`daemon/config.py` *and* give it a caller, or `tests/test_reachable.py` fails unless it is declared
PENDING with the milestone that owns it.

**Anything the daemon can *do*** — something new in front of the model, something new
written down. It goes in `daemon/companion.py`, once, and both conversation endpoints
get it. Adding it to `daemon/loop.py` is how voice ended up recording every spoken
turn and embedding none of them: two implementations of one thing, and only one of
them complete. What genuinely belongs to an endpoint is *transport* — the wire, and
when it is safe to write to it. That includes voice's injection timing, which is
measured and must stay in `daemon/voice/conversation.py`: `clientContent` sent
mid-generation kills the answer.
