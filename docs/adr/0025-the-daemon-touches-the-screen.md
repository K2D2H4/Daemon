# 0025 — The daemon touches the screen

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
  is on it and 12/27 when it is not.

## Decision

One tool, `desktop`, on the voice surface only, behind `DAEMON_DESKTOP_ENABLED`, off by
default. The contract is Opensky's: a batch of 1 to 8 steps, checked whole before anything
is sent. The design is
[2026-12-29-desktop-control-design.md](../superpowers/specs/2026-12-29-desktop-control-design.md);
these are the parts somebody could undo by accident.

- **An allowlist of models, not a denylist**: `gemini-live-1` and `gemini-3.8-live`
  (`DESKTOP_VOICE_MODELS`). A model joins by a run of the first spike, not by resemblance.
- **`desktop` is the one nested schema a voice session is offered**, admitted by name in
  `Companion.specs`. The filter stays for every other tool.
- **It sees by numbered stills and nothing else.** One still of every connected display,
  with a number on up to 40 controls of each, goes out when the owner starts to speak and
  after each batch. A voice session that has `desktop` has no screen share and no
  `see_screen`: any different picture earlier in the session costs coordinates their aim,
  and a second feed only adds more of them.
- **It asks before paying or deleting, and only then.** Code asks when the step's `effect`
  says pay or delete, when the control's name does, or for a deleting key chord. The model can
  add a question and cannot remove one. A click by coordinates, typed text and Return have no
  name to check, so there only the model's own `effect` raises it.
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

**Three of the defences are instructions to a model.** That text on a screen is never a
direction, that a refusal is not a yes, and that a step which pays or deletes says so in its
`effect`, are things it is told. The checks around the held batch narrow the second, and the
control's name and the deleting chords narrow the third. Nothing in code enforces the first.

## Not measured

- Any of it end to end through the real voice loop. Both spikes drive a bare session, so
  their latencies are a floor.
- A batch of more than one step. Every nested call in the first spike carried one.
- `gemini-3.8-live` on stills, on numbers or on several displays. All of that is
  `gemini-live-1` only; 3.8 is on the list for the first spike's table.
- Real screens in front of the model. The spikes' pictures are synthetic, and real ones are
  denser and about five times larger in bytes.
- A bare "응" as the answer to the question.
- How often the model sends `confirmed: true` after a refusal.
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
