# Proactivity — she wakes, looks, and decides for herself

**Status:** design, approved by the owner · 2026-12-30
**Part 2 of 3.** Part 1 (memory foundation, v0.1.89) made facts carry kind, age and
evidence. Part 3 ingests Gmail and Slack; this part is built so those become two more
things she can read, not a second design.

## Why

The owner wants Daemon to feel like a real personal assistant — OpenAI dots, Pickle,
Meta Muse — in their words: *진짜 사람같이 느껴졌으면 좋겠어. 실제 비서처럼 할일도
챙겨주고 이전 대화도 이어가고 유용한 소식도 알려주고, 꼭 내가 지정한 게 아니더라도
스스로 판단해서 결정할 수 있어야지.*

What she has actually sent first, from the resident log (81 proactive messages,
2026-08 → 2026-12):

- **Most are one template.** `topic` candidates fire because an entity *exists* and has
  not been mentioned: "llm-wiki 이야기 안 한 지 좀 됐네요", "Sendbird 소식 끊긴 지 좀
  됐네요", "UJET 이야기 안 한 지 좀 됐네요". On 11-26 and 11-27 she sent five of these a
  day, ninety minutes apart — the cooldown, met exactly.
- **They are wrong about the world.** "Kiwi 이야기 안 한 지도 오래됐네요. 요즘도 잘 쓰고
  계세요?" (Kiwi is the owner's dog). "김대현 님 소식 요즘은 좀 들으셨어요?" (the owner
  is 김대현).
- **The rest are filler.** "오늘따라 조용하시네요", "한동안 조용했네요. 잘 지내고 계시죠?"
- **Nothing learns.** An ignored message and an answered one change nothing next time.

Part 1 fixed the memory under this. What is left is the shape: code picks a reason from a
fixed list (open loop, emotion, silence, pattern, topic, association, calendar), a
deterministic gate times it, and the model is asked only to word it
(docs/CONTRACTS.md non-negotiable 7). Every message above is that design working as
specified. The owner rejected a middle way — the model chooses *what*, code chooses
*when* — because *결국 코드가 정해둔 한계에 부딪힐 듯. 이럴 거면 AI 모델을 쓸 필요가
없지.*

## Goals

1. **She decides.** She wakes on her own, reads what is going on, decides whether to say
   anything, what, on which channel, and what to look up first. Staying quiet is a
   decision she makes and gives a reason for, not a gate's verdict.
2. **What she says is grounded and useful.** Three kinds the owner named, plus whatever
   she judges worth it:
   - *things to do*: a calendar event coming up, something the owner said they would do
     ("이번 주까진 립싱크 달아줄게"), a date in a fact;
   - *picking a conversation back up*: an unfinished thread, a question left open, how
     something the owner was worried about turned out;
   - *useful news*: something new about what the owner is actually working on or cares
     about, found by a search she chose.
3. **How much and when she talks is part of her personality and is learned.** Today's
   reactions shape the rest of today; a week of reactions becomes rules in
   `persona/learned.md` that shape every later wake.
4. **She offers, she does not act.** On her own she reads and looks things up; anything
   that changes the world (a mail, an event, a document) is offered — "해 둘까요?" — and
   done only once the owner says yes in a turn of their own.

## Non-goals

- Gmail and Slack ingestion (part 3). The wake reads through one interface so part 3
  adds sources, not code paths here.
- Computer control. The Opensky-parity computer-use work on another branch gives Daemon
  control of the Mac on **owner** turns. A self-initiated wake never gets those tools;
  revisiting that is a new decision, not a consequence of this one.
- A new UI. Transparency goes into the existing admin and Telegram.

## Anti-goals — failures even if everything "works"

- A message that could have been sent to anyone ("오늘도 좋은 하루 되세요").
- Talking about the owner, or herself, as a topic.
- A stream of messages that read like a scheduler fired, not a person who thought of you.
- Acting on the owner's behalf without being asked.
- Being steered by text someone else wrote — a web page, an old forwarded message, later
  an email — into sending the owner's data anywhere.

## Constraints

- **Single process, in-process scheduler** (non-negotiable 9). The wake is an APScheduler
  job, not a worker.
- **Markdown first, sqlite a mirror** (non-negotiable 1). Anything durable the wake learns
  about the owner goes through the existing memory paths.
- **`persona/seed.md` is the owner's** (non-negotiable 5). Learned proactive behaviour
  lives in `persona/learned.md` under the existing anchor and change-rate policy.
- **`observations` is append-only** (non-negotiable 6).
- **Every tool call leaves an audit row** (non-negotiable 12), the wake's included.
- **Admin copy is English-only.** Telegram and speech stay in her Korean voice.
- **The text model today is `gemini-3.8-flash`.** Gemini 4 is refused for this account.

## Approaches considered

- **(가) Keep the pipeline, write smarter generators.** Safest and fully predictable, but
  she can only ever say what a rule anticipated. Rejected: it is the current design with
  better rules.
- **(나) The model chooses *what*, code chooses *when*.** A few planning passes a day
  write an agenda; a deterministic gate times delivery. Rejected by the owner: the code's
  limits would still decide.
- **(다) She wakes and decides (chosen by the owner).** The model gets the whole picture
  and decides whether, what, when and where, with three hard rails code keeps (below).
  The cost is the measured tendency of a model asked "should I speak?" to answer yes
  (docs/PLAN.md 6.2, judge.py's 2026-08-04 notes). This design answers that with what
  she can see — her own sends and how each landed, the owner's state, learned rules —
  instead of with rules.

## Design

### 1. The wake

A wake is one agent turn with `origin='agent'` and its own prompt, run by the scheduler.

**When she wakes.** She chooses. Every wake ends by naming her next wake time
(`next_wake_in`, clamped to 15 minutes – 6 hours) and why ("오후 2시 면접 30분 전에 다시
볼게"). Code also wakes her early on events: a calendar event entering its next hour, a
conversation having ended (~10 minutes after the owner's last message), the owner
coming back after a long absence (presence idle → active), and, from part 3, new inbound
mail or Slack. A missed or failed wake is retried on the next event or after 30 minutes,
never silently dropped (the "looks like a quiet week" defect).

**What she sees** — assembled by code, every wake:

- *Now*: local time and weekday; presence reading (idle seconds, foreground app, mic or
  speaker busy, screen locked); minutes since the owner last wrote.
- *Herself today*: every proactive message she sent in the last 24 hours with its
  channel, time and **what happened next** (replied after N minutes, 👍/👎, ignored,
  "그만"), and the reasons she gave for her last few silent wakes.
- *Who she is with this owner*: the seed, `persona/learned.md` (including learned
  proactive rules), and the owner block (name, address form).
- *The owner*: active facts as injected today (kind, age, evidence; part 1), `USER.md`,
  open threads from the last few days of conversation (quality `ok` only), entities with
  `proactive_eligible` true — the owner and the assistant are identity, never topics.
- *The day*: calendar events from now to end of tomorrow (the existing fixed read).
- *What she already looked up recently* and the search results still fresh.

**What she can do** — offered as tools on this turn only:

| tool | what it does | why it is safe without the owner |
|---|---|---|
| `recall` | search the owner's own memory and logs | nothing leaves the machine |
| `calendar_read` | read the owner's calendar for a window she chooses | read-only, the owner's own account, fixed endpoint |
| `notes_read` | read the owner's local knowledge base | read-only, local |
| `search_news` | she writes a query; **code** runs it against the configured search service and returns titles, snippets and URLs as untrusted text | the only thing that leaves is the query string, to one fixed service (as today's `topic` search, ADR 0015) |
| `say` | send a message now: `text`, `channel` (`telegram` / `voice` / `both`), `why`, `grounds` (fact ids, message ids, event id, search result) | goes only to the owner |
| `offer` | like `say`, but proposes an action ("내일 회의 자료 노션에 정리해 둘까요?") and records it, so an owner "응" in reply runs it as an ordinary owner turn | does nothing itself |
| `hold` | put something on the *later* list with an expiry and grounds | nothing is sent |
| `stay_quiet` | end the wake silently with a `why` | — |
| `next_wake_in` | when to look again, and why | — |

No other tool is offered, and `tools/policy.py:decide` refuses anything else on a wake
turn regardless of mode (see §5). Tool rounds per wake are capped (e.g. 6) so a wake is
bounded in cost and time.

**Two steps, in her own judgement: find, then weigh.** The prompt orders the wake as
(1) what is worth telling the owner, then (2) for each, *is it worth interrupting them
right now* — the value of saying it now against the cost of interrupting (Horvitz's
expected-value test, 1999). It is a sequence for her reasoning, not a rule code checks;
it exists because a model asked only "should I speak?" fires a false alarm about half
the time (ProactiveBench, Lu et al. 2024).

**What can wait, waits.** Only the time-sensitive (an event about to start, something
blocked on the owner) and the clearly timely go out at once. Everything else she judges
worth saying goes on a *later* list (`hold`, a tool) with an expiry, and comes out
bundled at a natural break: when the owner starts talking to her, when presence shows a
pause, or at the few good moments a day she has learned for this owner. Batching a few
times a day is what improved attention and sense of control in a 237-person field study
(Duke); bounded deferral — hold until a break, up to a maximum delay — is Horvitz's.
The list lives in the day's journal (markdown), so a restart does not lose it.

**Grounding is required, not suggested.** `say` and `offer` must cite at least one
ground that code can resolve: a fact id, a message id, a calendar event, or a search
result returned during this wake. A message with no resolvable ground is refused back to
her in the same turn ("근거가 없는 말은 보내지 않는다") and she may try again or stay
quiet. This is the one content check code makes; it does not judge *whether* to speak,
only that what she says is about something real.

**Model.** Routed as a new task, `Task.PROACTIVE_WAKE`, hosted (`gemini-3.8-flash`
today). The local judge path is retired.

### 2. The three rails code keeps

These are the only limits code imposes; everything else is her judgement.

1. **The owner's word wins.** "그만", "오늘은 조용히", "말 걸지 마" (and the admin
   pause) set a hold — until a time the owner names, end of day by default — during which
   no wake may `say` or `offer`. She still wakes and may note things for later. Recognising
   the phrase is her job on the owner's turn (a `quiet_until` tool on owner turns); the
   hold itself is code.
2. **No voice into a call or a meeting.** If the presence reading says the mic or speaker
   is busy, or the foreground app is a call/meeting app, a `voice` channel is downgraded to
   Telegram. The asymmetry from docs/PLAN.md 6.4 stays: an ignored text costs nothing,
   a voice in a meeting is an accident.
3. **Two fuses.** At most 30 `say`/`offer` and at most 100 wakes (scheduled and
   event-triggered together) per local day, with at least 15 minutes between scheduled
   wakes. Not targets — breakers for a bug or a loop; a normal day is expected at 20–40
   wakes. Hitting either logs loudly and holds until local midnight; the admin shows
   both counts and the day's model cost.

The old cooldown, quiet hours, per-kind budgets and silence threshold are removed.
Their settings are dropped with a startup warning if still set.

### 3. Learning how much and when to talk

**Within a day** she reads her own sends and their outcomes every wake (§1), first in
her context — an ignored message is a signal (Meta's test sent no second follow-up after
an ignored first). Nothing more is needed for "two ignored, so slow down".

**The owner can turn her up or down in words.** Beyond "그만" (rail 1), "좀 덜 말해",
"더 자주 말해도 돼", "아침엔 말 걸지 마" on an owner turn write a proactive-scope rule
straight away (`origin='owner'`, outside the weekly change cap, which governs only what
she infers herself) — the less / more / off control Muse gives in words.

**Across days**, reactions become observations, and observations become persona rules:

- Code records, per sent message: the channel, local time, the grounds' kind (event /
  thread / fact / news), and the outcome — replied (with latency), 👍/👎, ignored for 6
  hours, or told to stop. Outcomes land on `proactive_utterances` (existing `responded`,
  `label`; latency and outcome added — schema change stated in the ADR).
- Once a day (inside the nightly reflection), code writes plain observations from those
  rows — "news about MuseTalk at 21:00 got a reply in 3 minutes", "a check-in at 09:10 was
  ignored" — to the append-only `observations` table with `origin='system'`.
- The weekly persona evolution already turns observations into rules under the anchor and
  change-rate policy. It is extended to know that some rules are about *timing and
  amount* ("아침 10시 전엔 답이 거의 없다", "기술 소식엔 반응이 좋고 안부 인사는
  무시한다") and to write them under a `## 먼저 말 걸 때` heading in `learned.md`, which
  the wake reads. The existing minimum-observations gate (5) and per-week change cap keep
  one bad day from rewriting her.

### 4. Transparency

- Every wake writes one line to a daily markdown journal, `memory/proactive/YYYY-MM-DD.md`:
  time, what triggered it, what she looked up, and either the message with its grounds or
  the `why` of staying quiet. This is the file to read when she says something odd.
- The admin Proactive view lists today's wakes from that journal, the current hold, the
  fuse count, and the learned proactive rules.
- Telegram keeps 👍/👎 on her messages.

### 5. Contract changes (ADR 0024)

- **Non-negotiable 7** is replaced. New text, in substance: *proactive speech is decided
  by one bounded agent turn per wake; code supplies the context, the tools of §1 and the
  three rails of §2, and refuses an ungrounded message; it does not decide whether she
  speaks.* ADR 0016 and the candidate/gate/judge pipeline are superseded.
- **Non-negotiable 10** gains one narrow, named exception: on a **wake** turn
  (`origin='agent'`, `kind='proactive_wake'`), exactly the tools in §1's table may run,
  enforced in `tools/policy.py:decide` by name and turn kind, never by mode or setting.
  Every other origin-agent turn stays toolless. The reasoning to record: the wake's
  context contains text others wrote (recall, search results, later mail), so every
  offered tool either sends nothing off the machine or sends only a query string to one
  fixed service; no tool takes a URL, a recipient or a path outside the knowledge base.
- `proactive_utterances` gains outcome columns; `proactive_candidates` stops being written
  (kept for history).

### 6. Carried over from part 1

- **A proactive voice session is not the owner talking.** Today a voice session opened to
  speak her line sends every tool call with `origin='owner'` from the first moment
  (`voice/conversation.py`). The opening turn is `origin='agent'` and tool-less; the
  session becomes an owner session only from the owner's first utterance.
- **`proactive_eligible` gets its caller** (the wake's entity list), an assistant-name
  setting (`DAEMON_ASSISTANT_NAME`, default `벨라`), and alias matching so a merged owner
  note still counts as the owner.

### 7. How we will know it works

- **Replay before shipping.** A fixture day built from a copy of the real store (via
  `.backup`) is replayed through the wake with the clock stepped every few minutes; the
  run lists every message she would send and every silent wake's reason. The owner reads
  that list before it goes live. Acceptance, from the anti-goals: no "○○ 이야기 안 한
  지" template, no message without a resolvable ground, no owner-as-topic, nothing sent
  during the stepped "meeting" window as voice.
- **After a week live**, from the journal and outcomes: reply rate on her messages vs the
  old pipeline's, the share the owner marked 👎, how many "그만"s. The owner's own verdict
  decides; the numbers say where to look.

## Decided by the owner

- (다): she wakes and decides; code keeps only three rails — the owner's word, no voice
  into a call or meeting, and fuses (30 messages and 100 wakes a day, scheduled wakes at
  least 15 minutes apart).
- From how other agents do it: think often, speak against a separate, higher bar; batch
  what can wait; treat no reply as a signal; let the owner turn her up, down or off in
  words.
- How much and when she talks is part of her persona and learned from experience and
  memory.
- (가) for acting: on her own she reads and looks things up; anything that changes the
  world is offered and done only on the owner's yes.
- (가) for reading: only tools that send nothing off the machine, plus searches code runs
  for a query she chose. Computer control stays an owner-turn capability.

## Calls made after the builder check (the designer's, not the owner's)

- **An `offer` stores no action.** It is her message plus a record linking the owner's
  reply to it. The owner's "응" is an ordinary owner turn: the model works the action out
  afresh with the owner's tools, and the wake's search results are not carried into that
  turn's context. Storing tool arguments chosen on a wake — whose context holds text
  others wrote — and running them on "yes" would launder that text into owner authority.
- **The owner's tool switch still wins.** With `DAEMON_TOOLS_ENABLED` off the wake runs
  with no tools beyond `say` / `offer` / `stay_quiet` / `next_wake_in`. The wake's tools
  go through `ToolRunner` (audit rows), not straight to the MCP bridge as ADR 0015's
  code-run search does today; `decide` gains the wake branch after the global switch and
  before the origin refusal.
- **`notes_read` reads one configured root**, `DAEMON_NOTES_DIR` (the owner's is
  `/Users/gimdaehyeon/llm-wiki/wiki`). Paths are resolved and refused outside it,
  symlinks included. Unset: the tool is not offered.
- **Switch over after the replay, not before.** The wake ships behind
  `DAEMON_PROACTIVE_MODE=wake|pipeline` (default `pipeline`) so the owner reads the replay
  first and the week-later comparison has a baseline. The old pipeline, `Task.PROACTIVE_JUDGE`
  and its settings are removed in a follow-up once the owner keeps `wake`.
- **Timing rules are a column, not a heading.** `persona_rules` gains `scope`
  (`persona` / `proactive`); `learned.md` renders the `## 먼저 말 걸 때` section from it.
  Proactive rules have their own weekly change cap so they do not crowd out personality
  rules. Frozen `schema.sql` change, stated in ADR 0024.
- **Earlier search results count as grounds for 48 hours.** Each result is written to that
  day's journal with an id (`s:<date>:<n>`); a ground resolves if the id is in the last two
  days' journals. This keeps queries — the only thing that leaves the machine — down.
- **"Note for later" is the journal.** A hold suppresses `say` and `offer` only; anything
  she would have said goes into the journal's line for that wake, which the next wake reads.

## Left to the builder

- Prompt wording, the exact context budget and how much history fits.
- The event-trigger thresholds (how near an event, how long after a conversation).
- Which call/meeting apps count for rail 2 (start from presence.py's existing list).
- How `offer` is linked to the owner's reply (Telegram reply-to, or the next owner turn
  within a window).
- Whether the old candidate generators survive as *context* the wake can read (e.g. the
  open-loop detector as a list of unfinished threads) rather than as triggers.
