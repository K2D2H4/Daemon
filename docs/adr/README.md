# Decisions

One file per decision that would be expensive to rediscover. Not a log of
everything — [PLAN.md](../PLAN.md) carries the design and the git history carries
the rest. These are the ones where the *reasoning* is the valuable part, and where
someone could reasonably undo them by accident.

A recurring shape here is worth naming up front: **several of these record a
measurement overturning something we had inferred from documentation or SDK
source.** Where a doc and a socket disagreed, the socket won. Any ADR below that
says "measured" was checked against the real thing, and the number is in the file.

| | decision | status |
|---|---|---|
| [0001](0001-borrow-the-memory-design.md) | The memory layer is borrowed, not invented | accepted |
| [0002](0002-one-process-sqlite-markdown.md) | One process, SQLite, markdown as source of truth | accepted |
| [0003](0003-file-ownership-is-the-anchor.md) | File ownership split is the persona anchor | accepted |
| [0004](0004-hosted-native-audio-for-voice.md) | Voice is hosted native audio | accepted, argument revised |
| [0005](0005-vectors-belong-in-m1b.md) | The vector index moved into M1b | accepted |
| [0006](0006-reachability-and-acceptance-gates.md) | Reachability and acceptance are required gates | accepted |
| [0007](0007-no-default-hosted-provider.md) | The hosted provider has no default | accepted |
| [0008](0008-three-stages-one-model-call.md) | Proactivity is three stages, one model call | accepted |
| [0009](0009-images-in-the-message-contract.md) | Images in the Message contract | accepted |
| [0010](0010-supersession-needs-an-id-not-a-name.md) | Supersession keys off an id, not a name | accepted, measured, partly superseded by 0022 |
| [0011](0011-the-file-holds-more-than-it-injects.md) | core.md holds every active fact, not the injected ones | accepted, measured |
| [0012](0012-voice-is-its-own-axis.md) | Voice is its own axis, not a preset tier | accepted |
| [0013](0013-split-the-presence-signals.md) | Split the presence signals | accepted, measured |
| [0014](0014-provider-is-the-axis.md) | The provider is the axis; presets are gone | accepted |
| [0015](0015-code-may-search-where-the-model-may-not.md) | Deterministic code may search on a proactive turn; the model still may not | accepted |
| [0016](0016-proactive-default-flips-to-speaking.md) | The proactive default flips from silence to speaking | accepted, overturns 0008 in part, superseded by 0024 in wake mode |
| [0017](0017-the-neutral-moment-not-the-matched-pose.md) | The face waits for the neutral moment; pose matching covers the tail | accepted, measured |
| [0018](0018-a-declared-expression-is-not-a-tool-call.md) | A declared expression is not a tool call; rule 12 splits rather than weakens | accepted, measured |
| [0019](0019-the-seed-is-authored-not-unreachable.md) | The seed is authored by the owner, not unreachable by code | accepted, measured, refines 0003 |
| [0020](0020-lip-sync-makes-a-clip-ambient.md) | Lip-sync makes a clip ambient; a clip runs to its own end | accepted, measured, scopes 0017 |
| [0021](0021-the-calendar-read-happens-before-the-gate.md) | The calendar read happens before the gate, not after it | accepted, measured, extends 0015 |
| [0022](0022-facts-carry-age-and-evidence.md) | Facts carry their age and evidence; a fact may leave without a successor | accepted, measured, changes schema.sql (v10), overrides 0010 in part, §2 partly superseded by 0028 |
| [0023](0023-the-renderer-is-a-child-process.md) | The talking-head renderer is a child process | accepted, measured, scopes 0002 |
| [0024](0024-she-wakes-and-decides.md) | She wakes and decides for herself | accepted, changes schema.sql (v11) and tasks.py, replaces CONTRACTS non-negotiable 7, narrows 10, supersedes 0016 in wake mode |
| [0025](0025-the-owner-may-choose-a-shell.md) | `run_command` may be a shell, behind a switch that is off | accepted, reverses CONTRACTS 13 in part |
| [0026](0026-the-daemon-touches-the-screen.md) | The daemon clicks and types, by voice, behind a switch that is off | accepted, measured, reverses PLAN 10.5 |
| [0027](0027-a-session-may-wait-for-the-owner.md) | A session may wait for the owner | accepted, behind a switch that is off, narrows PLAN 6.5 |
| [0028](0028-memory-is-written-in-the-conversation.md) | Memory is written in the conversation; what was done is on the record | accepted, measured, changes schema.sql (v12), the protocol file `daemon/memory/base.py` and the log format, overrides 0022 §2 in part, names one exception to 0022 §3 |

## Format

Context · Decision · Consequences, and a line saying what would change our mind.
Short. A decision record nobody reads is the same as no decision record.
