# 0024 — She wakes and decides for herself

**Status:** accepted · 2026-12-30 · changes the frozen `daemon/memory/schema.sql` (v11) and
`daemon/tasks.py` · later sections follow as the plan's tasks land

## Context

Of 81 proactive messages between 2026-08 and 2026-12, most were one template ("X 이야기
안 한 지 좀 됐네요"), some were wrong about the world, and an ignored message changed
nothing about the next one. The candidate/gate/judge pipeline did this while working as
specified: code picked the reason and the moment, and the model only worded it. The owner
chose instead that she wakes, looks, and decides, with code keeping a few rails.

Full design: [2026-12-30-proactivity-design.md](../design/2026-12-30-proactivity-design.md).

## Decision

### 1. The schema and the task

`daemon/memory/schema.sql` goes from v10 to v11, additively — `ADD COLUMN` only, no table
rebuild, and the file is backed up first as v10 did:

| table | columns | for |
|---|---|---|
| `persona_rules` | `scope` (`persona` / `proactive`), `origin` (`owner` / `agent`) | timing-and-amount rules kept apart from personality rules |
| `proactive_utterances` | `outcome` (`replied` / `ignored` / `stopped`), `reply_latency_s`, `grounds`, `observed` | how a message landed, what it was about, whether it has been observed |

`daemon/tasks.py` gains `Task.PROACTIVE_WAKE`, a hosted role routed like reflection.
`proactive_candidates` is not written in wake mode; it is kept for history.

**Why `origin` is a column on `persona_rules`** (CONTRACTS non-negotiable 3): a rule the
owner asked for in words ("아침엔 말 걸지 마") is written at once and sits outside the
weekly change cap, while a rule she inferred herself does not. That difference decides what
the cap counts, so it cannot live in the text of `learned.md`, where the model that writes
rules could write the marker too.

### 2. The origin gate: one named exception, and one gap closed

CONTRACTS non-negotiable 10 said no tool runs on a turn that is not the owner's, and
that anyone needing an exception should stop and flag it. This is that flag.

**The wake exception.** A wake is a turn with `origin='agent'` and kind
`proactive_wake`, both; `TurnContext` gains `kind` to carry the second, and
`ToolPolicy.decide` gains `turn_kind`. On a wake, `decide` allows exactly
`WAKE_TOOLS` and refuses everything else:

| tool | what it can reach |
|---|---|
| `recall`, `notes_read`, `hold` | nothing leaves the machine |
| `calendar_read` | a read-only call to the owner's own account, fixed endpoint |
| `search_news` | one query string, to one fixed search service (as ADR 0015's search) |
| `say`, `offer` | the owner, and nobody else |
| `stay_quiet`, `next_wake_in` | nothing |

That column is the whole argument. A wake's context contains text other people wrote
- recalled rows, search snippets, note bodies - so the model on that turn may be
following someone else's instructions, and the list has to be safe even then. No tool
on it takes a URL, a recipient, or a path outside the notes root, so the worst a
hijacked wake can do is say something odd to the owner or spend a search query.

**By name and turn kind, never by mode or setting.** The wake branch returns before
the mode, the allowlist, the standing grants and `tool.risk` are read. A wake
therefore reads memory with `DAEMON_TOOLS_MODE=off`, and cannot run a shell with
`full`. Had the exception gone through the mode logic, `full` plus a granted MCP
tool would have handed a wake `send_gmail_message`. The same names are refused off a
wake, the owner's turns included: `say` on an owner turn would be a second way to
send a proactive message, past the grounding check and the fuses.

**Why the four outcome tools sit above the off switch.** `DAEMON_TOOLS_ENABLED=false`
is the owner saying the model may not act on the machine. `say`, `offer`,
`stay_quiet` and `next_wake_in` do not: they are how a wake ends. If the switch
refused them, a wake could neither speak nor name its next wake time, so turning
tools off would silently turn proactivity off, which has its own switch. The five
that look something up or set something aside do obey it.

**A proactive voice opening is not the owner talking.** Until now a voice session
opened to speak her line sent every tool call as `origin='owner'` from its first
moment, on the reasoning that a microphone has no relay path. That holds for a
session the owner starts. It does not hold for this one: the line comes from a wake,
the session holds the install's tools, and nobody has said anything yet. So
`VoiceConversation(agent_opening=True)` - passed by `app._speak_unprompted` only -
sends `origin='agent'` until the owner has spoken, and the policy refuses those
calls. "Has spoken" is the speech gate opening after the line's first audio, or a
user transcript being recorded, whichever comes first. The transcript alone would be
wrong: a spoken tool call arrives before its own transcript
(`daemon/tools/memory_tool.py:_turn_row`), so the owner's first request would be
refused. The tools stay declared on the session; as on every other turn, the offering
side is a convenience and `decide` is what refuses.

## Consequences

- A v11 file is refused by an older build. The way back is the `bak-v10-<stamp>` file beside it.
- Existing rules become `persona` / `agent`, and existing utterances have no outcome.
- A tool named like one of the nine cannot be registered for owner turns; it would be
  refused everywhere but on a wake.
- Without a local VAD the speech-gate signal does not exist, so a proactive voice
  session becomes the owner's only at the first recorded transcript, and a tool
  request spoken as the owner's very first words is refused once.
- `agent_opening` lasts while the line is still pending, like `opening_already_logged`.
  A reconnect after the line was said is an ordinary owner session even if the owner
  has not answered yet.

## What would change our mind

Another kind of rule that needs its own cap, or an outcome that is not one of the three,
would mean these `CHECK` lists were drawn too early and need a table rebuild.
