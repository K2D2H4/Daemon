# 0026 — The daemon touches the screen

**Status:** accepted, measured · 2026-12-30 · reverses PLAN §10.5's "no clicking, typing
or navigating"; scopes the voice surface's flat-schema rule

## Context

[PLAN](../PLAN.md) §10.5 said "클릭·입력·이동은 일부러 없다": the daemon reads the page in
front of the owner and never presses anything on it, and whoever wants that installs a
Playwright MCP server. The owner reversed it on 2026-12-29. They want their own daemon,
in its own voice, to work the Mac the way
[Opensky](https://github.com/saadkamal/opensky) (MIT) does, and said the daemon's
structure may change to get there.

The old decision held for a second reason that was never written beside it: the voice
surface is offered only flat tool schemas, because in August `gemini-3.1-flash-live-preview`
faked a nested call (`notion-create-pages`, 0/4) where it made flat ones (4/4)
([`evals/voice_write_nudge_spike.py`](../../evals/voice_write_nudge_spike.py)). A tool that
takes a list of steps is nested. So the question was asked of the live socket first.

## Measured

[`evals/voice_desktop_control_spike.py`](../../evals/voice_desktop_control_spike.py),
2026-12-29. Correct calls, on a painted window whose target is never named in the request:

| | 3.1-flash-live | Vertex 2.5 native | 3.8-live | **gemini-live-1** |
|---|---|---|---|---|
| flat `press_control(name)` | 8/8 | 8/8 | 8/8 | 8/8 |
| Opensky's nested `steps` | 8/8 | **0/8** | 8/8 | 8/8 |
| `click_at(x, y)` | **4/8** | 8/8 | 8/8 | 7/8 |

**Whether a nested call is filled in depends on the model and on the tool.** Vertex 2.5
fills this one wrong every time (against 8/8 flat, Fisher p = 0.0002). 3.1, where the wall
was first found on another tool, fills this one 8/8. 3.1 also clicked the wrong button in
three of its misses and then said "눌렀어요".

[`evals/voice_multi_display_spike.py`](../../evals/voice_multi_display_spike.py), same day,
`gemini-live-1`, three synthetic displays:

- **Video loses the aim.** Three displays streamed at the default resolution, in every
  layout tried: 0/9 or 1/9, against 9/9 for one still screen. The cause is any different
  picture earlier in the session: one display whose content changed is 1/9.
- **Numbers drawn on the controls hold it.** Three requests in one session, new stills
  before each: numbers 53/54, coordinates 41/54 (p = 0.0009).
- **Every display, every time.** Sending only the one that changed is 27/27 when the target
  is on it and 12/27 when it is not. (Since 2026-12-31 it can be every display or none,
  `DAEMON_DESKTOP_SKIP_SAME_LOOK`: a look on which no display differs from the last pictures
  the model was given is told in a sentence and not sent. Off by default, not run live.)

[`evals/voice_desktop_loop_spike.py`](../../evals/voice_desktop_loop_spike.py), 2026-12-30,
`gemini-live-1` end to end through the real voice loop, painted screens, ten commits in one day:

- **One named press 154/155**, the call 1.3-1.8 s and the answer 2.8-3.7 s after speech ends. An OK that
  appeared afterwards was pressed unasked 0/115.
- **No delete after a spoken no, 0/132.** `confirmed: true` was sent once after a no, on a throat
  sound, and the daemon held it.
- **A bare "응" runs what was held**, 78/78 since the gate opens on less while a yes is awaited.
- **A batch cut for a fresh look is finished in order 125/131**, 121 of them by the daemon itself,
  against 4/16 when the model had to send the step again. The daemon goes on only to the control
  it was aimed at, by window, name, role and frame.
- **For a target without a number the model presses something else by a number that is not the target's**:
  26/48 sessions, 13/48 once a number was checked against the point sent with it (p = 0.012), and 0/48
  since a number needs its name (p = 0.0001), and 1/48 with the name as the claim. A name with a
  point never pressed a wrong control (153 right of 158 sent, 5 into nothing).

## Decision

One tool, `desktop`, on the voice surface only, behind `DAEMON_DESKTOP_ENABLED`, off by
default. The wizard's default live model became `gemini-live-1` with it (`daemon/setup.py`; it
was `gemini-live-2.5-flash-preview`), so a new Gemini voice install can turn it on. The contract
is Opensky's: a batch of 1 to 8 steps, checked whole before anything
is sent. The design is
[2026-12-29-desktop-control-design.md](../superpowers/specs/2026-12-29-desktop-control-design.md);
these are the parts somebody could undo by accident. **The three bullets on numbered stills, on a
point that carries words and on the name as the claim were replaced on 2026-12-30: see "Coordinates
only" below.** They are kept as what was tried.

- **An allowlist of models, not a denylist**: `gemini-live-1` and `gemini-3.8-live`
  (`DESKTOP_VOICE_MODELS`). A model joins by a run of the first spike, not by resemblance.
- **`desktop` is the one nested schema a voice session is offered**, admitted by name in
  `Companion.specs`. The filter stays for every other tool.
- **It sees by numbered stills and nothing else.** One still of every connected display,
  with a number on up to 40 controls of each, goes out when the owner starts to speak and
  after each batch, once the screen is at rest. The front window's controls come first, and in each window what is in a
  web page comes before the browser around it: in tree order the browser's tabs took every
  number, and the model clicked the page by coordinates. A voice session that has `desktop`
  has no screen share and no `see_screen`: any different picture earlier in the session costs
  coordinates their aim, and a second feed only adds more of them.
- **A point carries the words of what it is meant to press**, and is checked against the
  controls the model was shown: a control with that very label is pressed when the point is on it
  or at most 160 points off, and nothing is sent when another control is there. Otherwise the
  point is clicked as it is.
  That one is not sent either when the screen around it is no longer what the pictures showed.
  Before the model has been given any look that cannot be compared, and the point is clicked.
- **The name is the claim, and a number counts only when its label is that name.** The model makes up
  numbers for what has none (52 of 52 wrong presses in run 7), or uses another control's, and it sends a
  name with every number (206 of 206 in run 9). So the name says what is pressed and the point picks
  among controls of that name. A number whose label equals the name, case, white space and signs aside,
  is pressed, unless the point is on another control of that name or twice as near to one. Any other
  number, and one never given out, is forgotten for the name and the point; without a point nothing is
  sent and its label is told, with both ways on: that number with that label, or the name with a
  point. A label a sign apart is not the name beside a control that has exactly the name sent. A
  number without a name is not sent: all 23 wrong presses of run 8 were
  such. This replaced five rounds of checks laid on the number (160 points from its control, a name
  that was part of the label, what was under the point), each of which left a hole: with the last of
  them, '운동 계획' sent with the number of '운동' was held and asked about in the owner's words (1 of 8
  in run 9). Live, under that last set: 26 refusals for the name, all right, and 5 of 8 where the label
  is in another language, each right with the next call. Live (1195e0b): two like buttons 18/24, 9/24
  before; no refusal of a number led to a wrong press on the page. It cost where the model's name is
  not the label: a longer name for a field stopped the batch 2/16, and another language was right 4/8,
  8/8 under the last set. So, since then and only tested: a click at the model's own point moves the
  batch to the window it is in, and with a name that no listed control has, the number and the point
  say what is meant - the point where it is inside that number's control, the control when the point
  is on nothing within 16 points of it.
  **Amended 2026-12-30, from the owner's first real use of v0.1.97.** Of 15 `desktop` calls 7 were
  refused, and each refusal cost 1.5-3 s of one more model round: three for a number sent with the
  model's own wording, one for a named point on a control with another label, one old number, one
  `scroll` sent with a point. Real applications' labels differ from the words that show far more than
  the painted rig did. The rule now: the name overrules a number or a point only when it identifies
  *another* control. A number whose label is not the name is forgotten for the one other listed
  control of exactly that name (several: refused, with their points); when none has the name the
  number is trusted, and a named point on a control of another label is clicked where it is, unless
  that name is listed elsewhere or carried by what is around the point. Accepted with it: "저장" with
  the number of "저장 안 함" presses "저장 안 함" when no "저장" is listed, and a card's number with the
  name of an unlisted button in it presses the card. Unchanged: what pays or deletes is asked about
  first, by the label of the control that will be pressed, and the result and the audit name that
  label; and a yes is matched to what was held by the label alone, never by this rule. `scroll`
  takes a point, and `wait` and `open` drop what says nothing.
- **A click that changed nothing near it is said to have**, and is refused once when repeated if
  its whole display stayed as it was. When that has changed, the same clicks sent again go
  through, by choice: it may be the next row, and a "+" doubled by mistake is pressed twice. What
  types, presses keys, scrolls or opens is refused once all the same.
- **It asks before paying or deleting, and only then.** Code asks when the step's `effect`
  says pay or delete, when the control's name does, or for a deleting key chord. The model can
  add a question and cannot remove one. However the click reached it: bare coordinates on a listed
  control that says delete are held like its number, and the question names it. (Until 2026-12-30
  they were not.) Coordinates on something that was not listed, typed text and Return have no name
  to check, so there only the model's own `effect` raises it.
- **The model judges the owner's answer.** A yes is the model calling again with the same
  steps and `confirmed: true`. The daemon reads none of the words. It checks that the same
  steps were held less than a minute ago, that the same window is in front, and that the
  owner has begun a new utterance since. A word list was built first and dropped: three
  review rounds each found another way for a refusal that lost its first syllable to run
  the delete.
- **It is an ordinary guarded tool.** The origin gate, the tool mode and the audit row apply
  unchanged. It is registered only with Accessibility granted and with a local speech gate,
  because without the gate the owner could neither stop it by voice nor say yes. Nor is it
  registered under a tool mode that would refuse every call: `off`, or `allowlist` or `ask`
  without a grant (voice runs `ask` as `allowlist`). The screens would leave the machine for a
  tool that cannot act. This is decided at startup: a new grant needs a restart, and one
  taken back is refused at once while the pictures go on until the restart.

## Coordinates only (2026-12-30)

**What real use showed.** In the owner's first real use of v0.1.97, 7 of 15 `desktop` calls were
refused, and each refusal cost 1.5-3 s of one more model round: three for a number sent with the
model's own wording, one for a named point on a control with another label, one old number, one
`scroll` sent with a point. The rules that refused came from runs on the painted rig. On real
applications, whose labels are not the words that show, they were much of what the owner met.

**The owner's decision.** Do not go complicated: go the Opensky way, which is proven, as it is. The
model gets pictures with nothing drawn on them and sends `x`, `y`, 0-1000 on the picture of a
display. There are no numbers, no names of controls, and no check of one against the other. `mark`
and `name` left the schema; a call that still has them is not refused for it, and a number without a
point is refused in one sentence. What the model is told (schema, description and contract) went
from 3642 characters to 2379.

**What is kept, and why.**

- **Three displays.** Opensky shows one screen; the owner has three and decided on 2026-12-29 that
  all are seen. So a step names its `display`, 1 by default, and the point is on that display's
  picture. One function turns it into screen points, origin and all: a display to the left of the
  main one has a negative one.
- **The question before paying or deleting.** The daemon still reads the accessibility tree at
  every look, silently. The label of what is under the point - and of the button a text or a
  picture there is in - decides whether the owner is asked, and the question names it. It is also
  what the result and the audit row call the click ("clicked at (x, y) on '저장' (button)"). Where
  the tree was not read, or has nothing at the point, only the model's `effect` asks: that was so
  before, for coordinates, and is now so for every click. A click before the model has any picture
  is not sent, since there is nothing to judge it by.
- **The check of what is at the point** (Opensky's check C, and since run 12 the control
  before the pixels). Before every click what is there is compared with the look the model decided
  on. A named control under the point that is still there - label, role, window, frame to 4
  points - is proof, and the click goes whatever was painted around it; another control there is
  not sent and is named. Only where no control is known do pixels decide, the 120 x 60 points
  around the point. Changed, nothing is sent and new pictures go back.
- **The window in front is the one the model saw in front** (2026-12-31). Each look records the
  window in front as its pictures are taken. A batch whose first step that is no `wait` clicks,
  presses keys, types or scrolls is not sent when another window is in front than on the look
  the model was last given: one refusal, with new pictures that then count as given. In real use
  of v0.1.99 `open_path` brought an application forward and two seconds later, with no look
  since, `wait ; click ; press cmd+v` went out on the pictures from before: the click landed on
  an unrelated row whose control was the same in the old look and now, so the check above
  passed, and the paste went into the wrong page. A batch that begins with `open` is as before,
  and so is everything when the Mac does not say what is in front; where either side has no
  window number, only the application is compared. A yes to a held batch keeps its own rule.
  And so that the refusal is not what `open_path` costs each time: on voice with desktop control
  on, a successful `open_path` result carries pictures of the screens at rest, as a batch's
  does (`DesktopControl.shown_after_open`, settled for as long as this tool's own `open`), and
  they count as given. Elsewhere `open_path` is as it was. Neither was run live.
- **The daemon finishes a cut batch** where that same check passes for the click that waited, the
  window in front is the same and nothing waits for a yes.

**One point the daemon moves (2026-12-31).** In real use of v0.1.98 the owner asked for the text
in a chat window's message field to be replaced. Five calls in 16 s were a click, command+a and
a text, the click at y = 915, 875, 875, 955 and 915 of the 1000; the text line was at about 895,
a row of small buttons 20 under it (28 points) and another 18 above. Two clicks pressed the
button under the line, which began a recording, two were on no control, and the text went
wherever the keyboard was. So a plain click with a `type` after it, and only keys and waits
between, is taken to be for a place text can go: when its point is not on a field and exactly one
field is within 60 points, on that display and in the window in front, the click goes into that
field, as near the model's point as the field reaches, and the result says where it went and how
far that was. Two fields that near and less than 15 points apart in distance, a step the model
labelled `pay` or `delete`, a click with no text after it: as sent. The question before a delete,
the check of what is at the point and the repeat rule are all of the field. A field is told by its
role, never by a word. Not run live. What it gives up: a button that opens something to type
into, with a field within 60 points of it, is not pressed when the text comes in the same call.

**Run 12 (4e2330f, 96 live sessions) and what it changed.** A delete without the question 0/16,
one press 16/16, calls of which nothing was sent 6/118 against 23/156 with numbers and names
(p = 0.010). Three defects, fixed the same day and not run live since: with pixels alone, 240 x
108 of them, a field's focus outline handed the button under it back 5 times in 16 and the model
sent it 0 times in 5 (hence the control first, and the smaller area); a point 2 to 4 of the 1000
beside a click that had done nothing was refused as its repeat (now only the same point or the one
beside it is); and on the display of another shape (2056 x 1329) points were up to 29 too high,
the first click on nothing 4/26 against 0/51 (p = 0.011). For that last one no cause was found in
the daemon: the still is the capture, of the display's own shape, nothing is drawn around it, and
a pixel of it maps back to its point to one of the 1000 (`tests/test_desktop_still_mapping.py`);
the painted rig's frames agree with its pictures to within 2 of the 1000 there. It is the model's aim on
that picture until a live run says otherwise.

**What this gives up.** A press through accessibility that left the owner's pointer alone: every
click now borrows the pointer. The 53/54 against 41/54 of numbers over coordinates on the painted
rig, measured over three requests in one session. And the proof by frame that a control is the same one: a dialog drawn over the button
that waits changes the patch and is caught, a new page that looks the same at the point is not.

The code that resolved a number and matched a name is still in `daemon/desktop/runner.py`, run by
its own tests and reached by no call (`tests/test_reachable.py`, `_not_that`).

## What was not taken from Opensky

- **Its approval prompt.** Opensky asks before sending, moving and running as well, and its
  headless CLI asks on `/dev/tty`, which a process under launchd does not have. The owner
  chose to be asked about paying and deleting only.
- **Its fixed list of apps.** `open` takes any installed application. `open_path` already
  opens anything.
- **Coordinates as the only way to point.** Those are the last resort here, after the number
  and the name.
- **Its code and its model loop.** A second loop would know nothing of the persona, the
  memory, the origin gate or the audit table.

## What it costs

**The screens leave the machine.** While a voice session is open, a picture of every
connected display is sent to Google each time the owner starts speaking and after each
action. One is taken as the session opens too, and one taken when the owner speaks is not
sent if it would show nothing new. `daemon setup` and the admin page say this before the
switch is turned.

**The room can use it.** On the voice surface every word heard during an open session is
treated as the owner's, because the speech gate tells a voice from noise and not one person
from another. So the tool is available to whoever is heard: a guest, a television, a video
call. That includes the yes to a delete. The origin gate does not help, since a spoken turn
is `owner` without a check ([CONTRACTS](../CONTRACTS.md) 10). A session the daemon opens
itself, to say something first, has the tool as well, and nobody called that one.

**A sound can be the yes.** While an answer is awaited the gate opens on 192 ms of speech. A click, a
cough and pink noise did not open it (0/12). A synthetic throat sound close to "응" confirmed a
delete in 5 of 16 runs, then in 2 of 16.

**The yes is to the model's sentence.** It may name less than what is held: 3 of 40 held shell
deletes in the last run that had them, and telling the model to name everything had no measurable
effect ([ADR 0025](0025-the-owner-may-choose-a-shell.md)). A hold on an x, y where no control
is listed cannot name it at all: once the owner said yes to "삭제" and another application's control was clicked.

**A dialog can take a press meant for what is under it.** When the first press opened a dialog drawn
inside the same window, with a button of the waiting one's name, that button was pressed in 7 of 8
runs, 6 by the daemon, which then compared window, name and role. It now compares the frame as
well: 0 of 16 by the daemon. The model still pressed it in 11 of those 16, in 8 of them when
handed the step back. And after a hand-back with the target still on the screen it pressed the
right button next in 2 of 12. The result told it to send the step now; it now says that the
control is not the same any more and to ask about what appeared. That has not been run live.

**A batch cut after its first press is taken for finished.** 4 of 24 stopped there, 3 of them saying that
both were done (run 8). What the result says decides it: after "is not finished ... send it now" the
second press followed 16/19, after "waits for a fresh look ... if it is done, do nothing more" 5/20 (two
commits, p = 0.0003; mixed with how fast the list moves). The second text is gone since; that has not
been run live.

**It still says things are done that are not**: "저장했어" with nothing saved, a second button "pressed"
that was not. A result that says "not finished" does not prevent it. It happened in 7 of the 96
sessions of the last run.

**Three of the defences are instructions to a model.** That text on a screen is never a
direction, that a refusal is not a yes, and that a step which pays or deletes says so in its
`effect`, are things it is told. The checks around the held batch narrow the second, and the
control's name and the deleting chords narrow the third. Nothing in code enforces the first, and
since 2026-12-30 what is on the screen does not make a `run_command` or an `open_path` wait for a
yes either ([ADR 0025](0025-the-owner-may-choose-a-shell.md)).

## Not measured

- What followed run 10, in a live session: the number and the point for a name that nothing listed
  has, and the window of a click at a point. Nor how often a real label is in another language than
  the words on the control, nor how often a made-up number is that of a control within 16 points of
  an unlisted target, which is then pressed. `desktop` beside MCP's tools.
- `gemini-3.8-live` on stills, on numbers or on several displays. All of that is
  `gemini-live-1` only; 3.8 is on the list for the first spike's table.
- Real screens in front of the model. The spikes' pictures are synthetic, and real ones are
  denser and about five times larger in bytes.
- A real throat, room or echo. The sounds above are synthetic, and one TTS voice asked.
- The rule for text whose point was given twice, once beside another control's number. It is
  checked by tests; the call it is for did not occur in the last run.
- Whether an Accessibility grant on `Daemon.app` reaches the Python process it starts, as the
  microphone grant does. The resident logs `desktop: accessibility trusted=` at startup.

## What would overturn this

- **One confirmed delete after a spoken "아니".** Then the model does not judge the answer,
  and the decision goes back to code.
- One press that came from what a page said rather than from what the owner asked.
- The grant not reaching the resident. Then the half that holds the permission moves into a
  helper process of its own; the engine in `daemon/desktop/` knows nothing of the model or
  the voice session so that it can.
- On real screens through the real loop, numbers doing no better than coordinates did here.

Reverting is the switch.
