# Contracts — read this before writing any code

This file exists so that work happening in parallel does not produce
incompatible code. **These are not suggestions.** If a contract is wrong, say so
and stop — do not quietly work around it.

Design rationale for everything here: [docs/PLAN.md](PLAN.md).

## Layout

```
daemon/
  tasks.py            Task enum — the LLM routing key. FROZEN.
  config.py           settings + the two routing axes (provider, proactive-judge-local)
  app.py              single-process entrypoint (FastAPI + APScheduler)
  companion.py        what the daemon can do, for both endpoints. Read this before
                      adding a capability to loop.py or voice/conversation.py.
  ollama_process.py   the local Ollama the daemon starts for embeddings. Only
                      app.py and daemon run's call site in cli.py import it
                      (rule 4).
  llm/
    base.py           Provider protocol, Message, Completion. FROZEN.
    gateway.py        LLMGateway: routes Task -> Provider
    providers/        ollama.py, anthropic.py, openai.py, gemini.py, openai_compatible.py
                      and gemini_search.py (Google Search grounding; not a Provider)
  channels/
    base.py           Channel protocol, InboundMessage, OutboundMessage. FROZEN.
    telegram.py
  tools/
    base.py           Tool + Executable protocols, Registry, ToolResult
    policy.py         ToolPolicy: the origin gate, modes, approvals. Read this first.
    builtin.py        the seven built-in tools
    web_search.py     web_search on an owner turn, and what the wake's shares:
                      the bounds on a query and the Searcher protocol. The
                      search itself is llm/providers/gemini_search.py.
    memory_tool.py    correct_memory: ends a curated fact on the owner's word
                      (adr/0022). Never creates or edits one.
    remember_tool.py  remember: the owner-turn tool that creates a memory, in the
                      conversation it is said in (adr/0028).
    recall_tool.py    recall: the owner's search of her own records, no model call.
    proactive_tool.py quiet_until, proactive_preference: the owner turns her down, up
                      or off in words. Owner turns, wake mode only; the second writes an
                      origin=owner rule under `## 먼저 말 걸 때` in learned.md.
    browser.py        fetch_page, list_tabs, read_page. Read the module docstring.
                      `system_state` delegates to proactivity/presence.py - one
                      implementation of the machine probes, not two.
    mcp.py            MCP client; the only file that imports the `mcp` package
    desktop.py        the `desktop` tool: voice only, nested by name (below)
    command_gate.py   CommandGate: a command waits for a yes after a read (rule 10),
                      except the call a remembered instruction is bound to (adr/0028)
    launch.py         what a launcher (.command, .app) is: run_command refuses one,
                      open_path starts it and leaves it running
    runner.py         ToolRunner: decide -> open the audit row -> execute -> complete it
  desktop/            the engine under tools/desktop.py: takes a checked batch, returns
                      what happened. Knows nothing of the model, the voice session or
                      the tool registry. Only app.py imports macos.py, the real driver.
  tui.py              terminal presentation: colours, boxes, CJK-aware widths
  memory/
    schema.sql        storage contract. FROZEN.
    store.py          sqlite access
    log.py            markdown log writer (the source of truth)
    actions.py        ActionLog: what she did, as `action` records in the same log
    sessions.py       which conversation a row belongs to (SessionTracker)
    standing.py       standing instructions and facts, read without a search
    timeparse.py      day words ("어제", "지난주") to dates, and relative days written out
    recall.py         Lane 1 — must make ZERO model calls
  session_pass.py     when a conversation is over and its pass runs; reflection.py
                      does the pass
  persona/
    loader.py         assembles seed.md + learned.md
  proactivity/        (M3)
tests/
  conftest.py         shared fixtures. Use them; do not invent parallel ones.
```

FROZEN means: do not edit without flagging it first.

`daemon/llm/base.py`'s `Message` now carries `images` and `daemon/voice/base.py`'s
`VoiceSession` now has `send_frame` - both additive, both for screen sharing,
justified in [docs/adr/0009-images-in-the-message-contract.md](adr/0009-images-in-the-message-contract.md).

`VoiceSession` also has **`send_images`**, additive and for the same feature, and it
exists because `send_frame` turned out not to be enough: a `realtimeInput.video`
frame written inside a tool round never reaches the model at all, so `see_screen`
described screens it had never received. `send_images` is the `clientContent`
image-part transport that does arrive, and it must be called *after* the
`toolResponse` - before it, the pending call is cancelled and the session goes
silent. Both directions measured; the numbers are in
`daemon/voice/base.py:VoiceSession.send_images` and `daemon/MEASURED.md`, and
`evals/screen_frame_arrival_spike.py` reproduces them. `send_frame` stays: it is the
live-share pump's transport, which has no tool round in it.

`send_images` has since gained **`turn_complete=`**, keyword-only and `True` by default, so earlier
callers are unchanged. `False` puts the pictures in the history without asking for an answer: it
is how a look goes out while the owner is still speaking.

`daemon/memory/base.py`'s `LoggedMessage` has gained **`reindexed`**, `False` by default. It is only
ever read back: the row was rebuilt from the markdown, so its `origin` is a guess from the role.

**`VoiceSession.images_in_tool_result`**, additive too, says whether a session carries a
result's images inside the `toolResponse`. It is true only for the models in
`daemon/voice/gemini_live.py:IMAGES_IN_TOOL_RESULT_MODELS`, which were measured reading them
there (`evals/voice_look_delivery_spike.py`), and only the look after a `desktop` batch goes
that way. A second model or tool needs its own measurement.

**A voice session is offered flat tool schemas only, with one exception: `desktop`**
([ADR 0026](adr/0026-the-daemon-touches-the-screen.md)). `Companion.specs` filters with
`daemon/tools/schema.py:is_flat_schema`, because a live model has been measured faking a
nested call instead of making it. Whether it does depends on the model and on the tool, so
the exception is admitted by name and registered only on the models in
`DESKTOP_VOICE_MODELS`, which were measured filling Opensky's one-step form of it. A second
one needs its own measurement on its own schema. (`delegate_task` is admitted by name too, but it is flat:
its name is there to keep it off the text surface.)

A voice session that has `desktop` is not offered `see_screen`, `start_screen_share` or
`stop_screen_share`, and no frame pump is built for it: any different picture earlier in the
session costs coordinates their aim, and a second feed only adds more of them.

## Non-negotiables

1. **Markdown is the source of truth. SQLite is a rebuildable index.**
   Deleting the sqlite file must never lose user data. Every write path writes
   the markdown first, then mirrors into sqlite. That includes what she did: a
   tool call on the owner's turn is an `action` record in the log before it is a
   row in `actions` (docs/adr/0028).

   **What a rebuild does cost, stated 2026-12-30.** The messages come back and are searchable, but
   whose words they were does not, so reflection does not read a rebuilt row (`reindexed = 1`),
   neither nightly (`Store.messages_for_day`) nor weekly (`Store.owner_rows_since`). A day that had
   not been reflected on before the file was deleted teaches nothing afterwards.
   A rebuild also loses a memory's `route`, `quote` and `no_mention`, and an action
   record's `outside`, which the markdown does not carry (docs/adr/0028 section 4).

2. **Recall Lane 1 makes zero LLM calls.** It is on the voice latency path. If
   you find yourself wanting a model call there, stop and flag it.

3. **Provenance is columns, never prose.** Never encode origin/importance/dates
   as markdown comments that a model could write or mangle. Columns only
   (`origin`, `session_kind`, `modality`, `created_at`, `importance`,
   `supersession_key`).

4. **Layering.** Nothing outside `daemon/llm/providers/` imports a provider.
   Nothing outside `daemon/channels/` imports a channel implementation.
   Callers use `LLMGateway.complete(task, ...)` and the `Channel` protocol.

5. **`data/persona/seed.md` is human-owned. Nothing the daemon produces may be
   written into it.** That asymmetry is the anchor that prevents personality
   collapse. `data/persona/learned.md` is AI-owned; humans only read it or
   request deletion - with one addition in wake mode: a preference about being
   spoken to first that the owner says on their own turn ("아침엔 말 걸지 마") is
   written there at once as an `origin='owner'` rule, outside the weekly cap
   (`daemon/tools/proactive_tool.py`, docs/adr/0024 section 5).

   **A standing instruction is not a learned rule, 2026-12-31**
   ([ADR 0028](adr/0028-memory-is-written-in-the-conversation.md)). A request
   about being spoken to first goes to `proactive_preference` and `learned.md`, as
   above (the tool exists in wake mode). Every other "from now on" - how to speak,
   what to do when asked for something - is a standing instruction: it lives in
   `data/memory/core.md` under `## 상시 지시`, is written by `remember` or a
   reflection pass on the owner's own words only, and never touches `seed.md`.

   **Restated 2026-08-26** (docs/adr/0019-the-seed-is-authored-not-unreachable.md):
   this used to read "code must never write to it", and that was never quite the
   rule — `daemon/setup.py` has always composed the seed from the wizard's
   answers. The rule is about *authorship*. Exactly two writers exist, and both
   carry only characters a person typed: `daemon/setup.py` (creates it, never
   overwrites) and `daemon/admin/seed_io.py` (the admin form's `PUT
   /admin/api/persona/seed`). A third one is not forbidden because three is too
   many — it is forbidden if anything that *thinks* is on the other end of it. No
   button that drafts a persona, no evolution pass that edits the anchor, no tool
   the model may call. `tests/test_admin_seed.py` fails if a second write route
   appears; the ADR also records, measured, that `write_file` under the default
   `DAEMON_TOOLS_ROOTS=~` can still reach the file, which is a gap that ADR names
   rather than closes.

6. **`observations` is append-only.** No UPDATE, no DELETE. Only `consumed_by`
   may be set later.

7. **Proactivity: she decides, in one bounded turn per wake.** Proactive speech is
   decided by one bounded agent turn per wake (`daemon/proactivity/wake.py`, at most
   `MAX_TOOL_ROUNDS` model calls); code supplies the context, the nine tools and
   the three rails, and refuses an ungrounded message; it does not decide whether
   she speaks. The nine tools are the ones non-negotiable 10's exception names. The
   three rails are the owner's quiet hold, no voice into a call or a meeting, and
   the two daily fuses (30 messages, 100 wakes). Every `say` and `offer` cites
   at least one ground code can resolve, and nothing the model writes outside those
   two tools reaches the owner. Every wake, however it ends, writes one block to
   `data/memory/proactive/YYYY-MM-DD.md` and names a next wake time
   ([ADR 0024](adr/0024-she-wakes-and-decides.md)). The candidate/gate/judge pipeline
   and the rule this one replaces - zero model calls before the gate, exactly one
   after it ([ADR 0016](adr/0016-proactive-default-flips-to-speaking.md),
   [ADR 0021](adr/0021-the-calendar-read-happens-before-the-gate.md)) - still
   describe `DAEMON_PROACTIVE_MODE=pipeline`, the default, until the follow-up
   that removes the pipeline.

8. **Timestamps** are ISO-8601 UTC with `Z`, stored as TEXT. Use one helper,
   do not scatter `datetime.now()` calls.

9. **Single process.** No Celery, no Redis, no Postgres, no separate worker.
   Background work runs on the in-process APScheduler. One exception, and it is
   not a worker: the talking-head face's renderer is a child process the daemon
   starts and that exits with it, because Core ML's `predict` holds the GIL
   ([ADR 0023](adr/0023-the-renderer-is-a-child-process.md)). A second request
   for a process is a reason to revisit this rule, not to add to that list.

10. **No tool runs on a turn whose origin is not `owner`.** Not in any mode, not
    with any setting, `full` included. `InboundMessage.authored_by_sender` is False
    for a forward or an inline-bot result, and recall replays arbitrary old text
    into every prompt - so without this gate, "look at this message" is a way to
    hand a stranger a shell. Enforced twice on purpose: `Companion.specs`
    (`daemon/companion.py`) offers such a turn no tools at all, and
    `tools/policy.py:decide` refuses every call regardless of mode, allowlist or
    standing grant. The offering side is a convenience; `decide` is the guarantee.
    The offering side lives with the capability rather than in an endpoint so that a
    second endpoint getting tools cannot get them ungated. If you find yourself
    needing an exception, stop and flag it.

    **What it does not cover, stated 2026-12-30**
    ([ADR 0025](adr/0025-the-owner-may-choose-a-shell.md)). The gate judges where a turn
    came from, not what is in front of the model during it.
    - **Voice trusts the room.** A spoken turn is recorded as `owner` without asking who
      spoke. The speech gate tells a voice from noise, not one person from another, so a
      guest, a television or a video call heard during an open session gets what the
      owner gets. That includes `desktop`, the spoken yes it waits for before it
      deletes or pays ([ADR 0026](adr/0026-the-daemon-touches-the-screen.md)), and the
      one a held command waits for (below).
    - **A forward is still in the window on the owner's next turn**, and that turn is
      offered tools. An `untrusted` row is therefore replayed inside a nonce-marked
      `relayed-message` block that says it is not the owner's own words
      (`daemon/companion.py:replayed`). A voice session's summary of the conversation so
      far uses an inline label instead of the block (`render_continuity`). A label is
      something the model reads, not a gate.
    - **What the model reads during an owner's turn** - mail, calendar, MCP results, web
      pages, files and their names - does not change whose turn it is. For every tool but
      `run_command` and `open_path` it is not gated at all. ADR 0025 lists this and the
      other open holes.

    **Extended 2026-12-30, for `run_command` and `open_path` only** (ADR 0025): once
    something that is not the owner's words has been read, a command, or opening anything
    but a web address, is held until the owner says yes on a later turn
    (`daemon/tools/command_gate.py`, asked by `ToolRunner` after `decide`). What was held
    stays so until that yes, also on turns that read nothing. It holds in every mode and has
    no setting. With the shell on, a command the model labels `effect: delete` is held the same
    way on any turn. That label is the model's judgement: a delete labelled `none` is not held. What was read is known by structure and never by its
    words: a tool declares `brings_outside_content`, a row has an origin, a delegated task
    is one. A command's own output does not count, nor do the screens that `desktop` shows (the
    owner's decision), and a `list_dir` listing counts only when
    a name in it could act inside quotes or end them (ADR 0025).
    **A new tool must declare which it is**; one that does not is taken to bring
    nothing, and `tests/test_command_gate.py` fails for a built-in that is silent.

    **One exception, 2026-12-30** ([ADR 0024](adr/0024-she-wakes-and-decides.md)):
    a proactive **wake** - a turn with `origin='agent'` *and* kind `proactive_wake`,
    both - may run exactly the nine tools in `tools/policy.py:WAKE_TOOLS`: `recall`,
    `calendar_read`, `notes_read`, `web_search`, `hold`, `say`, `offer`,
    `stay_quiet`, `next_wake_in`. `decide` allows them by tool name and turn kind
    and reads nothing else for a wake - not the mode, not the allowlist, not a
    standing grant, not `tool.risk` - so no setting widens the list, and anything
    else a wake asks for is refused in `full` too. Seven of the nine are refused on
    every turn that is not a wake, the owner's included. The other two are also
    ordinary read-only owner tools under the same names, each a different object
    in the owner's registry, decided on an owner turn like `fetch_page` is.
    One is `web_search` (`daemon/tools/web_search.py`) - except on a voice turn,
    where it is refused and she is pointed at `delegate_task`: a search would hold
    a spoken turn silent for seconds. The other, since 2026-12-31
    ([ADR 0028](adr/0028-memory-is-written-in-the-conversation.md)), is `recall`
    (`daemon/tools/recall_tool.py`), which runs directly on a voice turn too,
    because it makes no model call (2). The
    owner's `recall` returns only the owner's and the daemon's own records - what
    each said, the arguments of what she ran and never a result, facts whose
    origin is not `untrusted`, and notes on people - and leaves out, by column: a
    forwarded row (`origin='untrusted'`); a row rebuilt from the markdown
    (`reindexed`); an action of a tool that brings outside content in (`outside`)
    and every action of the same session written after the first such action or
    forwarded row; and her own line when its session read any, when she spoke
    unasked (`session_kind='proactive'`) or when it answers a delegated task
    (`channel='delegate'`); and a memory a pass withdrew as unverified
    (`status='retired'`, `status_by` `session` or `nightly`, and a
    `status_reason` that says nothing of the owner's stood behind it -
    `daemon/memory/recall.py:WITHDRAWN`). It does not leave out her line with no session id
    on the owner's own surfaces (a row older than schema v12), nor the
    owner-origin request row of a delegated task: no column says anything
    against them. Nor an action with no session id, which nothing writes: action
    records began with v12 and carry their turn's session, and a delegated task
    records none. So it
    declares `brings_outside_content = False` and a command after it is not held;
    the wake's `recall` shows everything and declares True. Every other origin-agent
    turn stays toolless, exactly as above. A wake's context holds text other people
    wrote (recalled rows, search results, note bodies), so the list is safe only
    because of what each tool can reach: `recall`, `notes_read` and `hold` send
    nothing off the machine; `calendar_read` is a read-only call to the owner's own
    account at a fixed endpoint; `web_search` sends one query string to one fixed
    search service (`search_news` until 2026-12-30; now Gemini's Google Search
    grounding, as a separate request code makes), and code then follows each
    result's redirect to the page's own address - a HEAD, or a GET whose body is
    never read, to public http(s) hosts only, carrying no query, no key, no cookie
    and nothing of the owner's, so that the address stored is real and a redirect
    address never is. "Public" is decided by what the host resolves to, before each
    hop: every address must be a global one, so a loopback or LAN address is
    refused however it is spelled or named. A name that changes its answer between
    that lookup and the connection (DNS rebinding) is not caught. Each result's
    chain is bounded by the clock, not by the far end; `say` and `offer` go only to the owner; `stay_quiet` and
    `next_wake_in` reach nothing. None takes a URL, a recipient, or a path outside
    the notes root - a tool that does cannot join the list. `DAEMON_TOOLS_ENABLED`
    off still refuses the five that read or set aside; the four outcomes stay, or
    the switch would silently turn proactivity off. Each call to a **registered**
    tool leaves its `tool_calls` row (12), allowed or refused, with
    `channel='proactive_wake'`; a name the wake's registry does not hold is
    answered by the runner before `decide` and leaves none, as on every other turn.
    And a gap closed in the other direction: **a voice session opened to speak her
    line is an agent turn, not the owner's.** Its tool calls go to `decide` as
    `origin='agent'` - and are refused - until the owner has spoken: the speech
    gate opening after the line's first audio, or a user transcript being recorded,
    whichever comes first (`daemon/voice/conversation.py`). Sessions the owner
    starts are `owner` from the first moment, as before.
    **And so is the result of a delegated task, said in the session that queued it**
    (2026-12-31, `daemon/voice_reports.py`): the text agent's reply is put to the live
    voice model as a prompt of the daemon's own, never recorded as a message of the
    owner's, and from then until the owner speaks - the speech gate opening, or with no
    gate a user transcript being recorded - a tool call in that session goes to `decide`
    as `origin='agent'` and is refused. The command gate is told that outside content was
    read, and keeps that through the owner's first utterance after it, the first turn in
    which a command can follow the result. The session itself stays one that has read
    outside content until it ends: an `outside` action record of `delegate_task` is
    written under its id, so a `remember` later in it is stored `pending`
    ([ADR 0028](adr/0028-memory-is-written-in-the-conversation.md)).

    **Extended 2026-09-01** ([ADR 0021](adr/0021-the-calendar-read-happens-before-the-gate.md)):
    a second kind, `calendar`, reads the owner's Google Calendar the same way -
    deterministic code, fixed read-only call, arguments chosen by code
    (`DAEMON_CALENDAR_EMAIL` plus a clock-derived window), zero tools offered to
    the model, and `judge.has_url` still the check that bounds what gets out. One
    thing about the shape below changes and only one: **the call happens in stage
    1, before the gate, not in stage 3 after it.** It has to, because unlike a
    `topic` candidate - whose subject `stale_entities` already found in sqlite -
    nothing but the calendar can tell stage 1 whether there is an event to speak
    about at all. Read that ADR before citing the paragraph below as "one search,
    after the gate": for `topic` that is still exactly right, and for `calendar`
    the placement, the cost shape and the retry behaviour all differ.

    **Split 2026-08-25** (docs/adr/0015-code-may-search-where-the-model-may-not.md):
    the model still may not choose or run a tool on a non-owner turn - that half is
    unchanged. What changed is that **deterministic code**, never the model, may
    issue exactly one read-only search on the proactive path, for a `topic`
    candidate that already passed the gate (`daemon/proactivity/judge.py` calling
    `daemon/proactivity/topics.py:search_titles`). The model is offered zero tools
    either way - `tests/test_judge.py::test_the_judge_is_offered_no_tools` fails if
    that ever stops being true - and it does not choose the query at call time: the
    query is `entities.name`, read by code with no model call in between to pick it.
    That is not a claim that `entities.name` is safe text, and round 4 of this
    task's own review corrected an earlier draft of this sentence that implied it
    was: `daemon/reflection.py` writes the column from the reflection model's own reading
    of the day's conversation log, so it **is** a prior model reply, one level
    removed. What actually bounds the risk is `daemon/proactivity/judge.py:has_url`
    running twice: once on the entity name itself, before any search or model
    call, dropping a `topic` candidate whose entity reads as a pointer right
    there (round 5, after three rounds tried and failed to build a safe
    exemption for it); and once on the model's reply, the output check ADR 0015
    names as its load-bearing defence, because that is the choke point between
    attacker-controlled search results and something the owner hears. Neither is
    an assumption that the query is trustworthy because code read it out of a
    column, and neither is a carve-out that lets a domain-shaped entity be
    spoken anyway. This path
    calls `daemon/tools/mcp.py:MCPBridge.call` directly, **bypassing
    `tools/policy.py:decide` entirely** - it is not subject to `mode=off`, the
    allowlist, or a standing grant, because it never goes through `ToolRunner` or
    the policy at all. That is not an oversight to close here: whether the bridge
    is even passed to the judge when the owner has tools switched off is a decision
    the wiring task (not this rule) makes explicitly, and it must be made in the
    open, not discovered later by someone assuming `mode=off` covers every call to
    the machine.

11. **The tool policy makes no model calls.** Same rule as recall Lane 1 and for a
    different reason: a gate that asks a model whether to open the gate is not a
    gate. OpenClaw's `auto` mode (an LLM reviewer for edge cases) was deliberately
    not ported.

12. **Every executed tool call leaves a `tool_calls` audit row.** That row is the
    owner's ground-truth record of what touched the machine, readable with `daemon
    tools log`; a tool that ran without one is a defect, which is why `ToolRunner`
    owns decide, execute and audit together instead of exposing them separately.
    The row is written before the tool runs, as `ran = 1` with `ok` NULL, and completed
    when it returns (2026-12-30). One still NULL is a tool still running, one that took
    the daemon down with it, or one whose completing write failed. A tool whose
    first write fails does not run. A command held for a yes has a row too: verdict
    `ask`, `ran = 0`.
    **Split 2026-08-26** ([ADR 0018](adr/0018-a-declared-expression-is-not-a-tool-call.md)):
    that sentence is unchanged, and what is carved out is what counts as a tool call.
    **A value the model declares which touches nothing outside this process is not
    one** - today exactly `set_mood`, which changes the face's expression and nothing
    else, so it has nothing to put in the row this rule exists to write. The boundary
    is mechanical, not a promise: it is absent from the registry, so no execution path
    exists to skip a row on; `daemon/voice/conversation.py` answers it before
    `ToolRunner` is reached, so the exemption is that the runner never sees it rather
    than a runner that sometimes omits a row; its argument is validated against the
    `Mood` type rather than trusted; and it is declared only when a face is attached.
    `tests/test_voice_conversation.py` fails if a `set_mood` call ever reaches
    `run_tools` and `tests/test_tool_loop.py` fails if it appears in the registry -
    **those tests are the rule, not coverage of it.** Anything else wanting on this
    list needs its own ADR and its own measurement; "every" having one named exception
    is a door, and that is the cost this split accepted. The
    reply the owner reads carries **only the model's answer** - the raw
    `run`/`write`/`rm` lines are not folded into it, in text or spoken aloud in
    voice, because narrating every call reads as clutter and the audit is the record
    that cannot be omitted or misrepresented by the model's prose. Tools are **on**
    by default, and the mode is **`full`** - a guarded
    tool runs without asking. What no mode can turn off is rule 10, the origin gate, and
    it covers only what rule 10 says it covers: in `full`, nothing in code stands between
    what the model reads on an owner's turn and a tool, except that a command, or
    opening something on this computer, then waits for a yes. (A shell command the model
    labels as deleting waits too, whatever was read.) `full` is the default
    because a companion that stops to ask before every action on the owner's own
    machine is the "chat with extra steps" this product exists not to be; `ask` and
    `allowlist` remain for anyone who wants a prompt before the machine changes. So
    `daemon doctor` has to say which way it is set - a capability nobody was asked
    about and which is reported nowhere is the silent state this project keeps being
    bitten by. The browser group - the one that reads an authenticated session the
    owner never named - stays off behind its own switch; MCP keeps its own switch
    too but defaults on, since it launches nothing until a server is configured.

13. **Code is never built from data.** Three places would be natural to get this
    wrong and all three are done the same way — the script is a constant and the
    values travel as `argv`:
    - `notify`'s AppleScript (a title with a quote in it would be AppleScript),
    - `read_page`'s JavaScript (it runs in a logged-in session),
    - `run_command` (by default there is no shell, so an argv vector, never a string).

    **Reversed behind a switch 2026-12-30**
    ([ADR 0025](adr/0025-the-owner-may-choose-a-shell.md)), for `run_command` only: this
    used to read "there is no shell", with no exception. With `DAEMON_TOOLS_SHELL=true`
    the owner has chosen one, and the command is a string a login shell reads. The
    injection class this rule removed is then back for every turn that counts as the
    owner's - text the model copies into a command can become a command. Rule 10 keeps a
    forwarded message's own turn away from it, makes a command wait for a yes once such text
    has been read, and does not cover what rule 10 says it does not cover. The switch is off by default and refused with any mode but `full`,
    because the other modes judge an argv and a shell string cannot be judged that way.
    `notify` and `read_page` still run constant scripts.

    **There must be no browser tool that runs model-supplied code.** Not
    `execute_javascript`, not an `eval` parameter, not a `script` argument. The
    owner's browser holds their sessions, and a page's author should not reach them
    through us. `tests/test_browser.py` asserts this of the browser tools and is meant to.
    **It is not true of `run_command`.** `osascript` can run JavaScript in a logged-in
    Chrome tab when "Allow JavaScript from Apple Events" is on, which is the setting
    `read_page` asks the owner to turn on. `osascript` could be run without the shell
    too; with the shell on, the instruction recommends it.

## Testing (required, not optional)

**Unit tests are not enough, and we learned that the expensive way.** A milestone
shipped with 470 passing tests and failed on first contact three separate ways:
`daemon run` refused to start, the bot never answered, and voice was reported
complete while nothing could reach it. Every one of those was invisible to unit
tests and obvious after thirty seconds of actually using the thing. So two more
kinds of test are required, and a change is not done without them:

- **`tests/test_reachable.py` — is it reachable?** Every `Task` needs a caller,
  every nameable provider needs to be buildable, every protocol implementation
  needs something that constructs it. Anything genuinely not built yet must be
  declared PENDING with the milestone that owns it. The check runs both ways: a
  stale PENDING fails too, so the file cannot quietly stop working. The recurring
  defect it exists for is *contract satisfied, unit-tested, unreachable*.
- **`tests/test_acceptance.py` — does the journey work?** Assemble the app the way
  the entrypoint does, drive a real conversation through it, and assert the whole
  chain the product promises: the reply, the markdown, the mirror, the vector, and
  the recall on the next turn. Fakes stop at the network edge, because the defects
  live between.
- **`tests/test_e2e.py` — does the *assembled daemon* work?** One layer further out:
  boot the real `create_app` and its lifespan, so the real `_build_io`, the real
  `_build_tools`, the real loop task and the real Telegram channel all run. Messages
  go in through `getUpdates` and replies are read off `sendMessage`, so every
  assertion is about what a person would see on their phone. Exactly three things
  are faked and all three are network edges: the model, the embedder, Telegram's
  HTTP. It also covers what the other two structurally cannot - a **restart** with
  the same data dir, and shutdown leaving nothing running.

And when you have run the suite, **run the product**. `pytest` passing is not the
same as it working, and the difference is where every defect above lived.


- `pytest` + `pytest-asyncio` (`asyncio_mode = "auto"`, so no decorator needed).
- **Every module you add ships with tests in the same PR-sized unit of work.**
- **No test may hit the network or a real LLM.** Use the `fake_provider`
  fixture. A test that needs an API key is a broken test. Verifying against a live
  API is not a test and lives in `evals/` — run by hand, never in CI — which is
  where a real-key check like the Gemini tool round-trip
  (`evals/m1c_text_tools_spike.py`) belongs. It is what catches a contract a mock
  cannot see, the way `thoughtSignature` slipped a green 2.5-pinned suite.
- Database tests use the `db` fixture (fresh schema in `tmp_path`). Never touch
  a developer's real data dir.
- Assert behaviour, not implementation. Prefer one clear failing assertion over
  five weak ones.
- Cover the failure paths that matter: provider raising `ProviderError`,
  malformed inbound message, non-allowlisted sender, corrupt/absent markdown,
  concurrent write to the same file.
- Run `python3 -m pytest` and `python3 -m ruff check .` before declaring done.
  Report actual output; do not claim green without running it.

## Style

- Python 3.13. `from __future__ import annotations`, modern generics (`list[str]`).
- Async everywhere on the I/O path. No blocking calls inside async functions.
- Comments explain *why*, not *what*. Match the density of the existing files.
- No speculative abstraction. If it has one caller, it does not need an interface.
- Code, comments, commit messages, and identifiers in **English**. Design docs
  in `docs/` stay Korean.

## Milestone scope

M1a, M1b, and M2 are done. M3's pipeline is done too — generators, gate,
judge, delivery, and the label loop are all wired — but its own gate stays
open: precision needs weeks of labels, not more code (docs/PLAN.md 8.2.2).

Now building **M4**:

> Two weeks of real observations make the personality shift felt (by which
> point the log is already three months old).

M4's code is done as well — `daemon/persona/loader.py` (assembles
`seed.md` + `learned.md`, read every turn), `daemon/persona/rules.py` (the
only write path for `data/persona/learned.md` and its `persona_rules` mirror),
and `daemon/persona/evolve.py` (the weekly pass: observations → rule
proposals, at most one model call) — wired into `daemon/app.py` (a Monday
05:00 job, one hour after reflection) and `daemon/cli.py` (`daemon persona`,
`daemon persona evolve --force`, `daemon persona forget <id> --why`).

Its gate has no input to measure yet, the same shape as M3's: the live
database before M4 held 0 observations, 0 persona rules, and no resident
process installed (no LaunchAgent). Blocked on wall-clock, not on code
(docs/PLAN.md 8.2.3).

And **M1c — PC control**, pulled forward from post-M4 (docs/PLAN.md 8.2, §10):

> It can read a file, run a command it has been allowed to run, and ask before
> anything else - and a forwarded message can do none of it.

That was the milestone's gate, and it describes mode `ask`. The default has since become
`full`, which asks only about a command after a read (rules 10 and 12), and a forwarded message can do none of it only
on the turn it arrives on (rule 10).

One piece: `daemon/tools/`, plus tool calling in the provider contract and four
tables in `daemon/memory/schema.sql`. Both frozen files were extended additively; nothing that
compiled before stopped compiling. No new `Task` - tool-using chat is still
`chat_text`, so routing is untouched.

The fourth table, `tool_grants`, was added later and is a *second* standing axis
rather than a widening of the first. `tool_allowlist` holds argv prefixes, and a
tool with no argv can never match one - so `mode=allowlist` was a permanent refusal
for `write_file` and for **every** MCP tool (`McpTool` is deliberately not
`Executable`), with no setting that reached it. `tool_grants` allows a whole tool;
`tools/policy.py:decide` reads it only for tools that are *not* `Executable`,
because a tool-level grant on `run_command` would be `mode=full` wearing one table
row. Rule 10 above is unchanged and covers it: a grant does not reach past the
origin gate, the switch, or `mode=off`.

Then **the browser group** (`daemon/tools/browser.py`), behind its own
`DAEMON_BROWSER_ENABLED`:

> It can read the page the owner is looking at, so they can say "what does this
> say?" instead of pasting it - and a forwarded message still cannot.

Still out of scope: the `osascript`-under-LaunchAgent question (PLAN.md §6.3.1).
The type-E associative candidate generator (PLAN.md §6.1) that used to be listed
here is built — `daemon/proactivity/candidates.py`'s `association_candidates`,
wired into `daemon/proactivity/tick.py` — and its one exception to "no user text
in a reason" is docs/adr/0013.

Pointing `daemon/proactivity/judge.py` at learned rules used to be out of scope
too — it deliberately stayed seed-only, a separate decision from M4
(docs/design/2026-08-05-m4-persona-design.md) — and no longer is: `daemon/proactivity/judge.py` now
calls `load_persona`, so a proactive utterance carries the same learned rules the
text loop and voice already do, one persona regardless of which path reached the
user. Decided 2026-08-11, in the same milestone that built type E.

The `recalled = 1` hygiene rule that was starving the observation table **was**
fixed, after being scoped out first: PLAN.md §4.2's rule 2 is retired, because it
cost 29 of 38 messages on a real day and blocked no loop — recall's hits are
injected as a system block and never become rows. Read
`Store.messages_for_day`'s docstring before reinstating any filter on that flag.
