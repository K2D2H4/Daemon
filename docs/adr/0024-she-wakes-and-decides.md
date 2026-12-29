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

## Consequences

- A v11 file is refused by an older build. The way back is the `bak-v10-<stamp>` file beside it.
- Existing rules become `persona` / `agent`, and existing utterances have no outcome.

## What would change our mind

Another kind of rule that needs its own cap, or an outcome that is not one of the three,
would mean these `CHECK` lists were drawn too early and need a table rebuild.
