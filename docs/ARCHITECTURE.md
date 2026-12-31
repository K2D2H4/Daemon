# Architecture

One process. Markdown is the source of truth, SQLite is a rebuildable index, and
every seam is a protocol so the implementations stay swappable. Design rationale
is in [PLAN.md](PLAN.md); the rules that follow from it are in
[CONTRACTS.md](CONTRACTS.md).

## The shape

```mermaid
flowchart LR
  subgraph entry["entrypoint"]
    CLI["cli.py<br/>run · setup · voice · install · reflect · proactive · persona"]
    APP["app.py<br/>composition root + lifespan + scheduler"]
  end

  subgraph channels["channels/"]
    TG["telegram.py<br/>long poll · allowlist"]
    PAIR["pairing.py<br/>8-char code · owner once"]
  end

  subgraph core["core"]
    LOOP["loop.py<br/>text transport"]
    VC["voice/conversation.py<br/>voice transport"]
    COMP["companion.py<br/>context · record+index · tools"]
    GW["llm/gateway.py<br/>Task → provider"]
  end

  subgraph nightly["nightly"]
    REFL["reflection.py<br/>one local day → facts · entities · observations"]
  end

  subgraph pers["persona/ · Monday 05:00, one hour after reflection"]
    LOADER["loader.py<br/>seed.md + learned.md → one system message, read every turn"]
    EVOLVE["evolve.py<br/>observations → rule proposals · at most one model call"]
    RULES["rules.py<br/>learned.md + persona_rules mirror · the only write path"]
  end

  subgraph proact["proactivity/ · pipeline mode: every 5 min · wake mode: a 1-min poll"]
    WAKE["wake.py<br/>wake mode only · one bounded turn · nine tools · three rails"]
    TICK["tick.py<br/>generate → gate → at most one utterance"]
    CAND["candidates.py<br/>4 kinds · no model call"]
    PRES["presence.py<br/>idle · foreground app · audio"]
    GATE["gate.py<br/>quiet hours · cooldown · budgets"]
    JUDGE["judge.py<br/>the one model call"]
    DELIV["delivery.py<br/>route · record · label button"]
    SPK["speaker.py<br/>says it out loud, locally"]
  end

  subgraph memory["memory/"]
    LOG["log.py<br/>markdown · fsynced"]
    STORE["store.py<br/>sqlite · provenance"]
    RECALL["recall.py<br/>Lane 1 · no LLM call"]
    OLLP["ollama_process.py<br/>starts the local embedder · app.py + cli.py only"]
    CUR["curated.py<br/>core.md · rewritten whole"]
    ENT["entities.py<br/>notes · wiki-linked · appended"]
  end

  subgraph out["providers"]
    OLL["ollama"]
    HOST["anthropic · openai · gemini · openai_compatible"]
    LIVE["voice/gemini_live.py<br/>native audio"]
  end

  CLI --> APP
  APP --> TG & LOOP & VC
  APP --> OLLP
  TG <--> PAIR
  TG -->|InboundMessage| LOOP
  LOOP --> GW --> OLL & HOST
  VC --> LIVE
  LOOP & VC -->|"one turn's words"| COMP
  LOADER -->|"persona system message"| COMP
  COMP -->|LoggedMessage| LOG --> STORE
  COMP <-->|"query / RecalledItem + its vector"| RECALL
  STORE --> RECALL

  APP -->|"04:00 local cron"| REFL
  CLI -->|"daemon reflect"| REFL
  STORE -->|"one local day, hygiene-filtered"| REFL
  REFL -->|"Task.REFLECTION"| GW
  REFL -->|Fact| CUR
  REFL -->|EntityDraft| ENT
  REFL -->|Observation| STORE
  CUR & ENT --> STORE

  APP -->|"05:00 local cron, Monday"| EVOLVE
  CLI -->|"daemon persona evolve"| EVOLVE
  CLI -->|"daemon persona forget"| RULES
  STORE -->|"unconsumed observations"| EVOLVE
  EVOLVE -->|"Task.PERSONA_RULE"| GW
  EVOLVE -->|Proposal| RULES
  RULES --> STORE

  APP -->|"5-min interval, registered only when enabled"| TICK
  CLI -->|"daemon proactive · --speak"| TICK
  TICK --> CAND & PRES & GATE
  STORE -->|"conversation rows · spent dedup keys"| CAND
  STORE -->|"what it already said today"| GATE
  PRES -->|Reading| GATE
  GATE -->|"Verdict: allowed + route"| JUDGE
  JUDGE -->|"Task.PROACTIVE_JUDGE"| GW
  JUDGE -->|Utterance| DELIV
  DELIV --> SPK & TG
  DELIV -->|"LoggedMessage · session_kind=proactive"| LOG
  TG -->|"one-tap label"| STORE
```

The two conversation endpoints are transports, and everything they both need is
`daemon/companion.py`: the current-time block, the persona, the standing
instructions, the tool rules, which of
the commitments in view are past, the recall block with its injection boundary, and
one message written to markdown, mirrored, and embedded. The time block leads
because it is a fact about the world rather than an instruction; commitments trail
the tool rules they don't qualify.
They are not one pipeline, and that is deliberate — text assembles a fresh prompt
per request while voice is a stream whose history the server holds and where a
message sent mid-generation kills the answer. Sharing the capability is free;
sharing a turn shape would hide that. The layer exists because it had already been
paid for: nothing embedded a *voice* turn, so what was said out loud stayed out of
the vector lane until the next restart.

Both arrows into `daemon/reflection.py` are the same object: `daemon reflect` and the
04:00 job are assembled by one function, `app.build_reflection`, because a job
nobody can run by hand is a job nobody can verify. The two into
`daemon/proactivity/tick.py` work the same way, through `app.build_proactive_tick` —
and there the CLI's default assembles *less*: no gateway, no channel, no speaker, so
`daemon proactive` cannot speak even by mistake. So do the two into
`daemon/persona/evolve.py`, through `app.build_persona_evolution`: the Monday job and
`daemon persona evolve` run the identical `PersonaEvolution`.

## Screen data flow

Two paths, both behind `DAEMON_SCREEN_ENABLED` (needing `DAEMON_TOOLS_ENABLED` too) and
both macOS-only. On demand, `see_screen` (`daemon/tools/screen.py`) shells out to
`screencapture`+`sips` — no new dependency — and returns `ToolOutput(content, images)`;
`daemon/tools/runner.py` carries `images` onto `ToolResult`, and `daemon/loop.py` attaches
them as a fresh `user` turn framed by `screen_note` rather than inside the `tool`-role
message, because a `user` turn holding an image is the one shape all five providers
accept (ADR 0009). Live and voice-only, `start_screen_share`/`stop_screen_share` toggle a
`ScreenSharePump` (`daemon/voice/screen_share.py`, the one file in this stack that imports
Pillow) that captures at `screen_fps` (default 1), dhashes each frame against the last one
*sent*, and forwards a frame to `VoiceSession.send_frame` only on real change or an elapsed
keepalive. Those two tools exist only because `app._build_tools` takes a keyword-only
`screen_share` param that only `run_voice` passes — the text registry passes none, so it
never offers them. Starting a share always speaks an acknowledgement (the explicit-signal
rule); a frame actually landing on Gemini Live's socket is implemented, not yet confirmed
against a live connection.

A voice session with desktop control has neither path. It sees as described next.

## Desktop control data flow

`desktop` clicks, types and opens things on this Mac, by voice only, behind
`DAEMON_DESKTOP_ENABLED` (which needs `DAEMON_TOOLS_ENABLED` and `DAEMON_SCREEN_ENABLED`).
Why, and what it costs: [ADR 0026](adr/0026-the-daemon-touches-the-screen.md).

`app._build_desktop` builds it once, for the runtime the resident's voice sessions share:
those the wake word opens and those the daemon opens to speak first. It does so only on a
live model in `DESKTOP_VOICE_MODELS`, with Accessibility granted to the resident, with a
local speech gate, and under a tool mode that would let it run. Otherwise the log names
the reason and the tool is not registered. `daemon voice` and the text registry never
have it.

1. **A look.** When the session opens, and whenever the speech gate opens on a new
   utterance, `daemon/voice/conversation.py` asks for one: `daemon/desktop/look.py`
   captures every display and, for the daemon alone, lists what can be pressed on them
   (`daemon/desktop/marks.py`). It goes out through `VoiceSession.send_images` without
   ending the turn. A look at unchanged screens is not sent again, unless an application
   is still building its list of controls, and none is taken while a batch runs or a
   question waits for its answer. With `DAEMON_DESKTOP_SKIP_SAME_LOOK=true` (off by
   default) neither is one whose every display shows what the last pictures the model was
   given did (`DesktopTool._new_to_them`): it counts as given, and the first of a session
   always goes.
2. **A batch.** The model calls `desktop` with 1 to 8 steps. `daemon/desktop/plan.py` checks
   it whole and cuts it where a click would need a new picture.
3. **The question.** If a step pays or deletes, nothing is sent: `daemon/desktop/confirm.py`
   holds the batch and the model asks. It runs when the model sends the same steps with
   `confirmed: true`, within a minute, with the same window in front, after the owner has
   begun a new utterance. Whether what they said was a yes is the model's judgement.
4. **The steps.** `daemon/desktop/runner.py` sends each at most once through the
   `DesktopDriver` protocol, and stops before the next one if the owner speaks, uses the
   keyboard or a mouse button, or the window changes. A click is a point, 0-1000 on the picture of
   a display, and is sent only while it is on what the model's look showed there: the same
   control, or where none is known the same pixels. A batch that begins by acting in the window
   in front is not sent at all when that is another window than on the look the model has.
5. **The rest of a cut batch.** After a fresh look `daemon/tools/desktop.py` sends the click
   that waited, and what follows it up to the next cut, without asking the model again. It
   does so only if `BatchRunner.goes_on` finds that click on what it was on, with
   the same window in front, and nothing in those steps needs a yes. Otherwise the
   rest goes back to the model. Each round costs a settle (`Looker.settle`: until two pictures
   in a row are alike, `daemon/desktop/stills.py`) and a look.
6. **The result**, as text, with a new look inside it, or after it on a model not measured
   reading it there. With that setting on, where the screens are as in the last pictures
   the model has, the text says so and no pictures come.

It is `guarded`, so the policy and the audit row are `ToolRunner`'s as for any other tool.

## Living memory

[ADR 0028](adr/0028-memory-is-written-in-the-conversation.md): memory is written
during the conversation, not only at night, and every surface reads the same one.

| | written by | lives in | read by |
|---|---|---|---|
| what was done | `Companion.run_tools` on the owner's turn, through `ActionLog` (`daemon/memory/actions.py`) | `action` records in the day's log, mirrored in `actions` | the next turns' window (`action_notes`), `recall`, the passes (arguments only, never results) |
| which conversation | `SessionTracker` (`daemon/memory/sessions.py`), one per surface | `session_id` columns | the session pass, `recall`, outside-text checks |
| saved in the turn | the `remember` tool (`daemon/tools/remember_tool.py`) | `data/memory/core.md` + `memory_entries` (`route='remember'`); `pending` if the session had read outside text, or text that is not the owner's is still in the window the model is shown | the next reply |
| standing instructions and facts | `remember`, the passes | `data/memory/core.md` (`## 상시 지시`, `## 지금`) | `StandingReader` (`daemon/memory/standing.py`): every text turn, voice opening, wake context |
| a lookup | - | - | the owner's `recall` tool (`MemoryRecall.lookup`), no model call |

**The session pass.** `daemon/session_pass.py` decides only *when*: a typed
conversation books a one-shot for `DAEMON_SESSION_QUIET_MINUTES` after its last row,
a voice session books one for three minutes after it closes - moved again while
the next wake goes on - and boot re-books what a restart lost.
`Reflection.run_session` does the pass: the same extraction with the session as its
range, plus the check `remember` was promised (promote, leave, or retire with the
reason). That check reads the conversation before and after the session as well
(15 minutes either side) and every command run in them, and a memory the owner asked
for is kept when the verifier only could not find it in the words - it is retired
only when the words go against it (ADR 0028, Corrections 2027-01-01). A settled session leaves `data/memory/reflections/sessions/<id>.md`. The 04:00
pass reads only what has no marker, then tidies: exact duplicates, a remembered
relative day written out as its date, what is past its date.

**Locks.** `pass_lock` keeps one tidy-up pass at a time and is held for a whole run;
the conversation never takes it. `catchup_lock` is for writing `data/memory/core.md`: passes,
`remember`, `correct_memory` and the admin's fact buttons take it, and a pass holds
it only while it writes.

## The nightly pass

`daemon/reflection.py` runs at **04:00 local time** — not UTC, because "overnight" is a
fact about the person asleep next to the machine, and a UTC 04:00 lands
mid-afternoon in KST. Late enough that the day is over, early enough that the
morning's first message already sees what it concluded. The job coalesces and
allows one instance, so a machine that was asleep at 04:00 reflects once when it
wakes rather than queueing a night per missed day; `Reflection.catch_up` covers
the backlog anyway, oldest first, and skips today because today is still being
written to.

**What it reads** is what no session pass settled (above): one local day of `messages`, selected by `log_file` rather
than a range over `ts` — the log is split on the *local* day while timestamps are
UTC, so a `BETWEEN` on `ts` would silently reflect on a nine-hour-shifted window.
One hygiene rule filters it (PLAN.md 4.2): rows from `proactive` and `reflection`
sessions are excluded, because letting the daemon's own speech become evidence is
a self-amplifying loop.

It also reads **what it already knows**: the active curated tier goes into the
prompt numbered by row id, so a fact can name the one it replaces
(`updates: <id>`). Without that the pass was write-only with respect to memory and
supersession fired only when the model happened to reinvent the same key string on
two different nights — [ADR 0010](adr/0010-supersession-needs-an-id-not-a-name.md)
has the measurement. The model is never given a delete: retirement is only ever a
side effect of a successor being written.

**What it writes** is four things, plus the artifact a human reads to check them:

| | markdown | mirror |
|---|---|---|
| curated facts, always injected | `data/memory/core.md` | `memory_entries` |
| entity notes, searched and wiki-linked | `data/memory/entities/` | `entities` · `entity_links` |
| observations, M4's evidence | in the artifact only | `observations`, append-only |
| standing instructions | `data/memory/core.md` `## 상시 지시` | `memory_entries`, `kind='instruction'` |
| the artifact | `data/memory/reflections/` | — |

The artifact is written first and is also the idempotence marker: if the file for
a day exists, the day is done. It is a file rather than a column because
`daemon/memory/schema.sql` is frozen, and because "this day has been reflected on" is
markdown-side state under non-negotiable 1 anyway.

Everything the model produced is treated as hostile input on the way in — names
are checked twice before becoming filenames (a blocklist, then a boundary on the
resolved path), `importance` and `confidence` are clamped rather than rejected,
supersession keys are narrowed to `[a-z0-9_]`, and a reply with no parseable JSON
writes nothing at all. `updates` is the sharpest of these, because it retires a
fact: it is accepted only as a positive integer naming a row that is still active
after everything earlier in the same pass has been applied, and a refused one is
reported and downgraded to a plain addition rather than dropping the fact. A half-applied reflection is worse than a skipped one,
because the day gets marked done either way.

## The weekly memory pass, and the one-time review

The nightly pass reads one day, so it can only touch a fact that day's talk
touches. `daemon/memory/consolidation.py` runs Monday 05:30 (beside persona
evolution, under the same `pass_lock`; it takes `catchup_lock` only while
writing) and shows one model call every active
fact plus the owner's last seven days; each ruling - keep, confirm, retire,
expire, merge, re-kind - is applied by code only on the owner's cited words, at
most five removals a run, announced in `data/memory/consolidation/` and
reversible from the admin. It then regenerates `data/memory/USER.md`, a view
whose one reader is a wake's context (`daemon/proactivity/wake_context.py`). Design and the override of ADR 0010:
`docs/design/2026-12-29-memory-foundation-design.md` §4, `docs/adr/0022-facts-carry-age-and-evidence.md`.

`daemon/memory/review.py` is the same idea run once, by hand, over a store that
predates all of it (`daemon memory review`, design §8): label the old voice rows,
find the words each existing fact rests on, rule on every fact, fix entity kinds
and duplicates. It differs in the one way that matters for a command that ends
facts: the plain command only **prints** the plan and saves it under
`data/memory/review/`; `--apply` applies that saved plan with no second model
call, and refuses if the facts changed since. The owner reading the whole plan is
what stands in for the weekly cap, which does not apply here.

## The weekly persona pass

`daemon/persona/evolve.py` runs at **05:00 local time on Monday** — one hour after
reflection, so a week's `observations` have already had the last night's reflection
land before evolution reads them. Registered the same way as reflection:
`max_instances=1`, `coalesce=True`, no misfire grace, so a laptop asleep at 05:00
Monday evolves once when it wakes rather than queuing a run per missed week.

Three gates run **before any model call**, in order, and `daemon doctor` checks
each of them the same way `PersonaEvolution.run` does:

1. this week's diary already exists (`data/persona/diary/YYYY-MM-DD.md`, dated by
   the Monday of the local week `now` falls in, not the day the pass happens to
   execute — so a scheduled Monday run and an hour-run `daemon persona evolve` on
   a Wednesday agree on which week's marker they are reading);
2. fewer than `persona_min_observations` (default 5) unconsumed observations exist
   — a handful must not be enough to conclude a pattern;
3. the active-rule budget (`persona_max_active_rules`, default 20) is already full.

Only past all three is `Task.PERSONA_RULE` called, with the identity anchor
(`seed.md`), the currently active rules, and up to `OBSERVATION_BUDGET` (60,
a ceiling on the prompt, separate from the gate-2 minimum) unconsumed
observations. The reply is treated as hostile the same way reflection's is:
bodies are clamped to `MAX_BODY_CHARS`, supersession keys are narrowed to
`[a-z0-9_]`, and any evidence id that was not actually in the unconsumed set
handed to the prompt is dropped. Proposals past `persona_max_new_per_cycle`
(default 3) for this cycle are **reported, not silently discarded** — the diary
records how many were dropped and why, the same asymmetry PLAN.md 6's proactivity
budgets and reflection's clamps both take.

**Write order is markdown, then mirror, then observation consumption** —
non-negotiable 1, same direction as every other writer. Unlike
`data/memory/core.md`, `data/persona/learned.md` has no unique index to make a
single insert atomic with its own retire, so `LearnedRules.add` computes the
whole batch's file content in Python first (current active bodies, minus
whatever this batch supersedes, plus the new ones), writes it durably via
`fs.write_private_replace`, and only then
retires the superseded mirror rows, inserts the new ones, and marks their
evidence `consumed_by`. A crash before the mirror write leaves a markdown file
ahead of the mirror — recoverable, because the diary marker was not written
either, so the pass simply reruns. A crash after would leave a mirror row with
nothing in the file, which non-negotiable 1 forbids.

Two proposals sharing a `supersession_key` in the same batch are resolved
**before either is written** — keeping the first, reporting the second as
discarded. This is the same defect PLAN.md 8.2.1 recorded for the curated tier
(two facts both keyed `location`, applied in order, the important half lost),
guarded against here before it can happen rather than after.

`daemon persona forget <id> --why "..."` is the one human-initiated write: it
rewrites `learned.md` without that rule's body and retires its mirror row, but
never touches `consumed_by` on the observations the rule was built from —
non-negotiable 6 makes `observations` append-only, and reverting it would let
next week's pass revive the same rule from the same evidence.

`daemon/proactivity/judge.py` calls `daemon/persona/loader.py`'s `load_persona`
(seed plus M4's learned rules), the same as the text loop and voice — decided
2026-08-11: leaving proactivity on the seed alone meant one personality that
spoke differently depending on which path reached the user, and the concern that
kept it seed-only (an unprompted line has the least context to carry the voice)
turned out to argue for including the rules, not against it. The seed alone is
still required: `Judge._persona` returns "" — no persona, no proactive line —
when `seed.md` is empty, even if `learned.md` is not.

## Proactivity: three stages, and exactly one model call

Every five minutes, and only when `DAEMON_PROACTIVE_ENABLED` is on — the job is not
registered otherwise, because an absent job says "off" more clearly than a disabled
one that still fires. The stages are separate objects on purpose (PLAN.md 6.1, and
non-negotiable 7):

| stage | file | model calls |
|---|---|---|
| reasons it might be worth speaking | `daemon/proactivity/candidates.py` | 0 |
| whether now is a safe moment, and where it may go | `daemon/proactivity/gate.py` | 0 |
| what to say — or nothing | `daemon/proactivity/judge.py` | **1**, after the gate |
| getting it there and writing it down | `daemon/proactivity/delivery.py` | 0 |

The order is the argument. Asked "should I speak?" as an open question a model says
yes almost every time — measured, PLAN.md 6.2.1 — so it is never asked that. Timing,
frequency and presence are settled by arithmetic first, and the model gets the one
question it can answer: given this reason, in this voice, is there a sentence.
Declining is a first-class answer and the common one.

**Presence is a reading, not a verdict, and it is three-valued.**
`daemon/proactivity/presence.py` reports what each probe measured — idle seconds,
foreground app, the microphone and the output device read separately — and `None`
when a probe could not answer, with the reason. `None` is neither "here" nor "away".
The gate owns the thresholds and stores the whole reading in
`proactive_utterances.gate_snapshot`, so a bad call is readable afterwards instead of
reconstructed. The microphone and the output device used to be one `audio_busy` bool;
splitting them was necessary once the wake listener started holding the microphone
whenever `DAEMON_WAKE_ENABLED` is on, because the merged bool then read the daemon's
own wake hold as "on a call" and made the speaker route unreachable while voice was
switched on ([docs/adr/0013](adr/0013-split-the-presence-signals.md)).

**Blocking and routing are different decisions**, and PLAN.md 6.4's asymmetry is why:
an ignored Telegram message costs nothing, a voice out of the laptop during a meeting
is an accident. So quiet hours, the cooldown and the budgets block the utterance,
while everything that bears only on interruption — an unreadable probe, a meeting app
in front, the microphone or the output device in use — costs the *speaker* and sends
the same words to Telegram (seven ordered rules in `Gate._route`). `DAEMON_VOICE_ENABLED`
is the one switch gating both a hosted voice session and this local-speaker path — a
second switch, `DAEMON_PROACTIVE_SPEAKER_ENABLED`, used to exist for the same reason the
paragraph above states (the two failure costs are not comparable), but `Gate._route`
already carries that asymmetry in its own seven rules, so the second switch only bought
"voice on" meaning two different things depending which file was read. Merged into one,
2026-08-11 (docs/adr/0013):

| | |
|---|---|
| `DAEMON_PROACTIVE_ENABLED` | speak first at all |
| `DAEMON_VOICE_ENABLED` | and out loud, including out of this machine's speaker |

There are also **two cooldowns**, which are not the same brake:
`proactive_candidates.cooldown_secs` is per-candidate ("do not raise *this* reason
again"), and `DAEMON_PROACTIVE_COOLDOWN_MINUTES` is the global gap between any two
utterances. Collapsing them would let five different candidates fire in five minutes,
each honouring its own.

**One utterance per tick**, and the loop stops there: the gate counts the day's budget
from rows already stored, so a second delivery in the same tick would read the same
pre-tick count and overshoot it. Anything still due is reconsidered five minutes later.

`daemon proactive` runs one round and prints the reading, every due candidate and
which rule allowed or blocked it, without calling a model. `--speak` lets it decide
and deliver. `daemon doctor` reports whether it is on, the budgets, and the label
tally with precision — plus a **blocker** if `data/persona/seed.md` is missing, because
the judge declines every candidate without one and proactivity would otherwise look
switched on and never say a word.

## Proactivity in wake mode: she wakes and decides

Behind `DAEMON_PROACTIVE_MODE=wake`. The default is `pipeline`, which is everything
in the section above, unchanged; in wake mode the five-minute tick is not registered
and this runs instead ([ADR 0024](adr/0024-she-wakes-and-decides.md), design in
`docs/design/2026-12-30-proactivity-design.md`).

```
poll (60 s, no model call)            app._proactive_wake_poll
  └─ schedule: is it time?            wake_schedule.py   her own next time, a calendar event entering
       │                                                 its next hour, 10 min after a conversation,
       │                                                 the owner back from 30 min idle, a retry
       └─ wake: one bounded turn      wake.py            ≤ 6 rounds of Task.PROACTIVE_WAKE
            ├─ context                wake_context.py    presence, calendar, recent talk, USER.md, her
            │                                            later list, how earlier messages landed,
            │                                            the proactive rules
            ├─ nine tools             wake_tools.py      recall · calendar_read · notes_read ·
            │    via ToolRunner → ToolPolicy.decide      web_search · say · offer · hold ·
            │                                            stay_quiet · next_wake_in
            ├─ grounds, rails         grounds.py         every say/offer cites something code resolves
            │                         rails.py           quiet hold · voice route · day fuses
            ├─ delivery               delivery.py        sqlite row first, then Telegram or the speaker
            └─ journal                journal.py         one block per wake in memory/proactive/YYYY-MM-DD.md
outcomes                              outcomes.py        replied · ignored after 6 h · stopped, as columns
  └─ nightly, after reflection        app._observe_outcomes   one origin='system' observation per
       │                                                      settled message, from columns only
       └─ weekly persona pass         persona/evolve.py  proactive-scope rules under
                                                         `## 먼저 말 걸 때`, read by the next wake
```

Code supplies what she sees, what she may call, and three rails; it does not decide
whether she speaks. Text outside a tool goes nowhere. A wake that fails is journalled
and tried again in 30 minutes - unless it had already sent something, in which case
the next wake comes when she asked for it. The journal, her later list and the quiet
hold are markdown only, so `daemon reindex` cannot lose them. The owner's "그만" and
"아침엔 말 걸지 마" reach a wake through two owner-turn tools
(`daemon/tools/proactive_tool.py`), registered in this mode only. In pipeline mode the
weekly pass keeps one rule scope, because nothing there reads the proactive section.

`python3 -m evals.proactive_replay` runs a past day through this same code with the
clock stepped and messages recorded instead of sent.

## Write order, and why it is not negotiable

`MemoryWriter.record` writes the **markdown first, then the sqlite mirror**, and
the markdown append is fsynced. Reverse either and a power cut leaves a row in
sqlite whose record does not exist in the file that is supposed to be the original.
The mirror can be rebuilt (`daemon reindex`); the markdown cannot.

What a rebuild cannot recover is provenance — `origin`, `session_kind`, `modality`
— because the markdown deliberately does not carry it, so a model cannot forge it
in prose. Rebuilt rows are flagged `reindexed = 1`, and reflection excludes them, nightly
and weekly: their origin is an inference, not an observation.

### `data/memory/core.md` takes three steps, not two

The usual order is markdown, then mirror. The curated tier needs one more step,
because that file is not appended to — it is a **rewrite of the whole active
set**, and only the mirror knows what a new fact *retires*. So `CuratedMemory.add`
does:

1. run the retire-and-insert **without committing**. The connection now sees its
   own uncommitted rows, so the file can be rendered from the post-insert
   ordering instead of that ordering being reimplemented in the renderer and
   drifting from the query.
2. write and fsync the markdown, atomically, via `fs.write_private_replace`.
3. commit the mirror.

**No `await` between 1 and 3** ([ADR 0028](adr/0028-memory-is-written-in-the-conversation.md),
corrections of 2027-01-01). Step 2 used to run on a thread; the await let another
connection's insert - the owner's next utterance, an action record - wait on the
write lock in sqlite's busy handler, which blocks the loop, so step 3 could not run
either and the other write failed "database is locked". The two fsyncs are now paid
on the loop (about 0.2 ms for a live-size file, `daemon/MEASURED.md`).

Read it by where each failure lands. A failure at 2 rolls step 1 back, so neither
side moved. A failure at 3 leaves the fact in the markdown and not in the mirror
— which is the recoverable direction, because `curated.rebuild` puts it back at
the next boot, which reconciles `data/memory/core.md` against a populated mirror too, or the next
`daemon reindex`. The reverse order fails the other way: a committed row
whose sentence never reached the file is a fact that exists only in the
rebuildable index, and no rebuild can invent it.

Since schema v10 ([ADR 0022](adr/0022-facts-carry-age-and-evidence.md)) the file
has sections - `## 지금` for active facts and `## 이력` for the ones that ended, and
since v12 `## 상시 지시` and `## 확인 대기`, the two headings a rebuild reads back -
and every change of status takes the same three steps: `CuratedMemory.set_status`
(retire, expire, restore) and `curated.expire_due` (a `valid_until` that passed,
run once at boot and inside every rewrite). Each bullet ends in a stamp such as
`— 상태, 9/2 확인`; it is rendered from columns and stripped on the way back in, so
a rebuild restores bodies and history but never a kind or a date - except three marks
read back since 2027-01-01 (ADR 0028, corrections): `~YYYY-MM-DD` (the row's end
date), `먼저 꺼내지 않음` and `사장님 복원`. A line the owner deletes by hand under
`## 상시 지시` withdraws that instruction at the resident's next boot, and a line they
reword replaces it - only when the owner changed the file: `data/memory/.core.md.written`
holds the hash of the last file the daemon wrote, and a file that is that text, or older
than it, is the daemon's own behind the mirror and is rendered again instead.

That is also why `daemon reindex` now restores all three tiers rather than just
messages. Boot (and a standalone `daemon voice`) replays the log - matching records
to rows by time and content, so a record lost in the middle is the one put back -
reconciles `data/memory/core.md` against the mirror, and when the mirror holds no memory at all
it runs the other two rebuilds as well, so a lost database
never gets `data/memory/core.md` rewritten from nothing. A rebuild that only replayed the log would drop every curated fact and
every entity note — the exact loss non-negotiable 1 exists to make impossible.
What it cannot restore is provenance: rebuilt facts come back with default
importance, no supersession key, and `origin='system'`, which is deliberately
visible so reflection can tell its own conclusion from a rebuild's guess.

### A proactive utterance inverts it, for the label button

`daemon/proactivity/delivery.py` writes the **sqlite row first**, then sends, then
logs the markdown. The `utterance_id` has to be on the 👍/👎 button before the message
leaves, or a fast tap resolves to nothing and the user is told their label was stale.
Non-negotiable 1 is about never losing *user data*; this row is our own bookkeeping
and `daemon reindex` can rebuild it from the markdown that follows.

If nothing reached the user the row is **deleted** and the candidate stays live and
un-fired. An utterance that reached nobody was not said: keeping it would spend the
day's budget on silence and put an unlabelable message into the precision numbers M3
is judged on. That delete is deliberate, and it is the one destructive write to
`proactive_utterances` — non-negotiable 6 makes `observations` append-only and says
nothing about this table.

The utterance is logged with `session_kind='proactive'`, which is what the hygiene
rules filter on. The daemon's own speech must not become evidence for the next
reflection, nor reset the silence clock that decides whether to speak again —
otherwise speaking is its own excuse to speak.

## The seams

| protocol | in | implementations |
|---|---|---|
| `Provider` | `daemon/llm/base.py` | ollama · anthropic · openai · gemini · openai_compatible |
| `Embedder` | `daemon/llm/base.py` | ollama (`bge-m3`) |
| `Channel` | `daemon/channels/base.py` | telegram |
| `Cursor` | `daemon/channels/base.py` | `memory.store.Store` |
| `MemoryWriter` · `Recall` | `daemon/memory/base.py` | `FileMemoryWriter` · `MemoryRecall` |
| `VoiceSession` · `AudioIO` | `daemon/voice/base.py` | `GeminiLiveSession` · `SoundDeviceAudio` |
| `DesktopDriver` | `daemon/desktop/driver.py` | `MacDesktopDriver` (`daemon/desktop/macos.py`) |
| `Presence` | `daemon/proactivity/base.py` | `MachinePresence` — macOS probes, unknown elsewhere |
| `Judgement` · `Speaker` | `daemon/proactivity/base.py` | `Judge` · a local speaker |
| `Reflection`'s collaborators | `daemon/reflection.py` | `CuratedMemory` (`daemon/memory/curated.py`) · `EntityNotes` (`daemon/memory/entities.py`) |
| `PersonaEvolution`'s collaborator | `daemon/persona/evolve.py` | `LearnedRules` (`daemon/persona/rules.py`) |

`Speaker` is deliberately not a special case of `VoiceSession`. The Live API has no
verbatim TTS path — `realtimeInput.text` is a prompt, so the model answers the text
instead of reading it — which makes saying a sentence we already chose a local job,
and one where nothing leaves the machine.

The last two rows are not protocols, and deliberately so: there is one writer per
tier (or per rule set) and a second would be speculation. Each is a seam because
`Reflection` and `PersonaEvolution` take their collaborators and an `LLMGateway`
as constructor arguments, which is what lets a test drive either pass without a
filesystem and lets `app.build_reflection` / `app.build_persona_evolution` be the
single place each is assembled for both the CLI and the scheduler.

Nothing outside `daemon/app.py` imports an implementation. `tests/test_reachable.py`
enforces the other half of that bargain: every implementation must be constructed
by something, or declared pending with the milestone that owns it.

## Routing

Two axes, computed rather than looked up in a table
([ADR 0014](adr/0014-provider-is-the-axis.md)). `DAEMON_PROVIDER` answers *whose
model* answers `Task.CHAT_TEXT`, `RECALL_ESCALATION`, `REFLECTION` and
`PERSONA_RULE` - `ollama` (fully local, no key) or one of the four hosted names.
`DAEMON_PROACTIVE_JUDGE_LOCAL` (bool, default true) answers whether
`Task.PROACTIVE_JUDGE` rides along with that provider or stays local regardless -
it belongs to a loop that wakes 288 times a day and whose correct answer is usually
silence, so hosted cost accumulates for nothing most ticks unless that trade is
made on purpose (a 4B model's habit of answering a contentless reason with an empty
pleasantry, PLAN.md 6.2.1, is the reason somebody would). Per-task
`DAEMON_ROUTE_OVERRIDES` win over both axes. `Task.EMBED` stays on `ollama`
unconditionally, independent of either axis, because it runs on every message and
every query.

`Task.CHAT_VOICE` is its own third axis, `DAEMON_VOICE_PROVIDER` (gemini or openai) -
independent of `DAEMON_PROVIDER` and of `DAEMON_PROACTIVE_JUDGE_LOCAL`, and never
`anthropic`: in native audio the model *is* both the brain and the voice, so it
cannot be pointed at a provider without a voice session. See
[ADR 0012](adr/0012-voice-is-its-own-axis.md).

`Task.PERSONA_RULE` follows `Task.REFLECTION`'s routing always: both write
conclusions that propagate into everything downstream of them — the curated tier
and entity graph for one, the whole personality for the other — so both follow
`DAEMON_PROVIDER` together rather than one of them getting its own axis.

## Latency budget (measured)

| | |
|---|---|
| recall Lane 1, total | ~121 ms — of which the embedder is ~117 ms |
| FTS5 lane / vector lane at 10k | 1.9 ms / 0.22 ms |
| voice: setup → first audio | 0.56 s → 740 ms |
| local chat, gemma3:4b | 1.7 s |
| one presence reading, all three probes | ~20 ms — ~200 ms when `osascript` is the fallback |

A presence reading is on a five-minute tick and on nothing else; the three probes cost
11–16 ms (`ioreg`), 7.7 ms (`lsappinfo`, median) and 0.1 ms warm (CoreAudio, 77 ms on
the first call in a process). None of it is on the voice latency path.

The embedder dominates recall and is mostly fixed overhead, so a smaller model does not
help. Voice hides it instead: recall starts from the *partial* transcript, while
the user is still speaking.

## Residency

`daemon install` writes a LaunchAgent or a systemd user unit. It carries no
secrets — the unit points at a working directory and the process reads `.env` from
there, because `launchctl print` echoes plists back and `~/Library` is backed up.
Residency is a precondition for M3: something that speaks first has to outlive the
terminal and the reboot.

## The face

`daemon/face.py` defines `FaceBus`, one per process, built in `create_app` and
handed by keyword to the conversation loop, the tool runner and the voice conversation -
each publishes an `Activity` or a one-shot mood as it works, and nobody subscribed
means the publish is a comparison. `daemon/face_routes.py` mounts alongside the
admin router and serves it: `daemon/static/face.html` is the page, an SSE stream
carries the bus, and clips play from `<data_dir>/face/` - unshipped, so a fresh
install shows no face until something is dropped there.

One more route, `/face/transitions`, serves a table the page uses to decide
*when* to cross from one clip to the next and *where* to enter the next one.
`daemon/face_match.py` builds it offline from the owner's own clips -
`daemon face-transitions`, never on the request path - and writes it to
`<data_dir>/face/transitions.json`, so the route 404s until that has been run
and the page falls back to cutting at frame 0. Which of its two mechanisms
leads is the decision worth knowing:
[ADR 0017](adr/0017-the-neutral-moment-not-the-matched-pose.md).

The mouth has a second implementation behind `DAEMON_FACE_LIPSYNC_ENABLED`, off by
default. `daemon/face_talkinghead/` renders it from the audio being spoken - each
clip is passed through a small face model and only the expression is driven by the
sound - and imports nothing from `daemon/`, so `daemon/app.py` is the only file that
names it (CONTRACTS 4). `_build_talkinghead` assembles the clip caches, the motion
networks (ONNX, in process) and the renderer (Core ML, in a child process the daemon
owns - [ADR 0023](adr/0023-the-renderer-is-a-child-process.md)) when the models and a
prepared cache are both present; `SpeechClock` feeds it through the `pcm_sink` the
voice conversation already accepts, the start of each answer is held back 0.3s so the
mouth is ready when the sound is, and `/face/frames` streams whole frames at 25fps -
pre-rendered ones while nothing is said. Anything missing - the switch, the models,
the cache - degrades to the pre-rendered clips with one log line.
