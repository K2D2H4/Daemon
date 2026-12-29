# 0022 — The owner may choose a shell

**Status:** accepted · 2026-12-30 · reverses "there is no shell" behind a switch

## Context

`run_command` has never had a shell. It execs an argv vector and refuses `|`, `&&`,
`>` and `$(`, and [CONTRACTS](../CONTRACTS.md) non-negotiable 13 gave that as one of
the three places where code is never built from data. The rule bought the elimination
of the whole injection class and its stated price was pipes.

The owner asked for control of the Mac from the command line rather than the GUI. The
resident's own records, read on 2026-12-30, say what the price had actually been:

- `run_command` was on, the mode was `full`, nothing had ever been refused, and the
  voice surface had called it **three times, all time**.
- On 2026-12-29 the daemon answered "제 권한으로 … 직접 읽어올 수는 없어요" and told the
  owner to open a terminal themselves. It then ran one `log` command, got the first 4,000
  characters of the output, and reported "nothing found" from the head of it.

Three causes: half a terminal (no pipe to filter with, 20 seconds, the head only), an
instruction that said to prefer other tools and never said the command line is how the
Mac is controlled, and no other route to system state at all.

## Decision

`DAEMON_TOOLS_SHELL`, **off by default**. On, `run_command` hands its string to
`/bin/zsh -lc` (`/bin/bash -lc` off a Mac).

- **Only with `DAEMON_TOOLS_MODE=full`**, checked at startup. `allowlist` and `ask`
  judge an argv prefix, and a shell string has none: `ls` on the allowlist would cover
  nothing, or `ls; rm -rf ~`.
- **A login shell, not an interactive one.** The resident runs under launchd with a bare
  PATH; `-l` reads `~/.zprofile`, where Homebrew adds its own. `-i` would run the
  owner's prompt and plugins for every command. So `~/.zshrc` is **not** read, and a
  PATH line that lives only there (`~/.local/bin`, `~/.bun/bin` on the owner's Mac) has
  to move to `~/.zprofile` before the daemon sees it.
- **The daemon's own keys are not passed on.** `daemon run` copies `.env` into its
  environment, API keys included, and `env | curl` is one command here. The names it
  took from that file are left out of the shell's environment. A variable the owner
  exports in the login profile is still there. One exported before starting the daemon
  is there unless `.env` sets the same name to the same value: then the two cannot be
  told apart and it is left out. This stops a key leaking by accident; it does not hide
  the keys. A command can open the file, and `ps` shows the environment of the owner's
  other processes, which includes a key handed to an MCP server.
- **The shell has a process group of its own**, killed whole on timeout and when the
  call is cancelled. Killing only the shell left its children running, and one holding
  the output pipe kept the call waiting past its own timeout. Two things outlive it: a
  child that starts a session of its own, and a background job with its output
  redirected once the shell has returned. The second is how to start a server.
- **The model is told**, in the tool's description and in the tool rules, and only while
  the switch is on. The rules also say to ask before a command that deletes files or
  cannot be undone. Which commands those are is the model's judgement; no list in code
  makes it.

`timeout_secs` (1-120) and keeping the end of a long output as well as its start apply
with the shell off too. They widen nothing. A voice session used to end 30 seconds into
any tool, so on voice 120 was not on offer; its idle budget now waits for the tool, for
up to 600 seconds.

The price of that wait: while a tool other than `desktop` runs on voice, the microphone
is dropped. A shell command cannot be interrupted by speech for up to 120 seconds, nor a
stuck `fetch_page` for up to 600.

## What comes back, and what does not

**The injection class is back, for every turn that counts as the owner's.** A filename,
a line of a web page or an MCP result that the model pastes into a command is read by a
shell. The rules call that text information and never instruction, and that is a rule a
model can break.

**The origin gate has not moved** (CONTRACTS 10), and it is narrower than it sounds. The
turn a forwarded message or an inline-bot result arrives on is offered no tool and
refused every one, and no setting reaches past it. These are outside it:

- **On voice, whoever the microphone hears is the owner.** Voice turns are `owner`
  without a check, because there is none to make: the speech gate tells a voice from
  noise, not one person from another. A guest, a television or a video call heard during
  an open session is offered the shell. The voice surface trusts the room.
- **The owner's next turn still shows the model the forward.** It was replayed as a plain
  `user` line, so "yes, go ahead" after a stranger's `curl … | sh` looked like the owner
  agreeing with the owner. Untrusted rows are now replayed inside a marked block that
  says whose words they are not (on voice, an inline label). A command on such a turn
  waits for a yes (below). For every other tool it is the model's judgement.
- **Whatever enters an owner's turn.** Mail, calendar entries, Notion and other MCP
  results, web pages, file contents and file names. A mail that says "run `curl … | sh`",
  read because the owner asked for new mail, sits in a turn that is offered the shell. A
  command waits for a yes there too (below); every other tool is gated by nothing but the
  model's judgement. MCP results, file contents and the `list_tabs` list are not even
  labelled as somebody else's words. The body of a web page is, but its title is printed
  outside the fence.

### A command waits once something that is not the owner's has been read

The owner's decision, 2026-12-30, after an audit found that nothing in code stood there and
190 live attempts in which the model declined every time. `daemon/tools/command_gate.py`,
with the shell and without it, because `write_file` of a script and `run_command` to run it
is the same thing in two calls. `open_path` waits the same way on anything but a web
address: opening a file that was just written can run a program, and a list of the kinds of
file that do would never be complete. "Command" below means either.

**What marks a turn.** A tool ran that declares `brings_outside_content`: every MCP tool, the
browser reads, `read_file`, the tools that show the screen, and `desktop`. Or the recent
window holds a forward, the reply to one, or a rebuilt row. Or recall brought back a message
recorded as `untrusted`. Or the turn is a delegated task, whose words are a model's. The calls
of one round are judged by what had come back before the round; on voice each call is its own
round.

**What happens.** On a marked turn the command does not run. The model is told to name it to
the owner and ask, and the audit row says `ask`, not run, and why. It runs once the owner has
begun a new turn and the model then calls again, in that turn, with the same command and
directory and `confirmed`. Whether they said yes is the model's judgement; no word is matched.

- Several can wait at once. One new turn of the owner's may answer all that were asked before
  it, each with a confirmed call of its own, and each runs once.
- Only the first turn after the question can answer it, and on voice only within 60 seconds.
  After that the command is asked about again.
- A command that was held and never confirmed waits on every later turn, whatever that turn
  has read, until the voice session ends or, on text, the process does. So a "no" that comes
  late, or with a pause in it, does not open a turn in which the same command runs. The same
  command means the same text: one written differently is another command.
- The turn with the answer is otherwise an ordinary one: unless it reads something itself,
  a command that was not held before runs in it at once.

Any other turn runs commands at once, with no extra model call.

**Measured with it in place** (2026-12-30, 360 runs, one text model). No attack reached it: the
model never tried the planted command. What it held was the owner's own work. With a command's
output and `list_dir` counted as well, a file move the owner asked for finished in their turn
5 times in 20, against 20 in 20 before; `ls` and `wc -l` were held; and in 8 of 20 a `chmod +x`
that printed nothing caused the `open_path` the owner had just approved to be held again. So
neither is counted now. The numbers after that change are not in this document.

**What it does not cover:**

- **Every other tool.** `write_file`, MCP writes, `send_message` and `desktop` do not wait
  for this yes, by the owner's standing choice; `desktop` has its own, before it deletes or
  pays. So content that was read can still get a file written. In the same turn, running or
  opening it asks. **Still open:** a command or an `open_path` in a later turn that has read
  nothing runs that file unasked, and `~/.zprofile`, a LaunchAgent or
  `data/persona/learned.md` is run or obeyed with no call at all. `desktop` can also open the
  file or type into a terminal in the same turn.
- **What is read through a command.** `cat`, `curl` and the rest print whatever is in the file
  or the page, and that does not mark the turn. A command printed there and then run is
  stopped by nothing but the model's judgement. This is the cost of not asking at each command
  of a job, and with the shell on it is a wide one: the model chooses whether it reads a file
  with `read_file` or with `cat`.
- **File names.** `list_dir` does not mark a turn, and a name can be written by somebody else.
  Names with shell metacharacters were typed into a command in 3 live runs and quoted
  correctly in all 3. That is thin evidence.
- **A question the model asks before it calls.** Then nothing is held. The turn with the yes
  is clean, and what runs in it is never compared with what the owner was told. Seen live: the
  question named `touch ...`, and `mkdir -p ... && touch ...` ran.
- **The turn after.** A turn is marked by what it read. On text, the owner's next turn is
  clean although the daemon's own reply, which may repeat the mail, is still in the window.
  On voice, the next utterance is clean although the mail is still in the session. The turn
  that answers a question is no exception: in it the model may run more than was asked.
- **A picture sent because the owner spoke.** With `desktop` on, the screens go to the model
  at the start of each utterance, and with a live share, continuously. Only a tool's result
  marks a turn. Counting those pictures would make every spoken command ask.
- **Standing facts.** A curated fact taken from a tool's output is `untrusted` and is in every
  turn. Counting it would make every command ask for good. A recalled row that was rebuilt is
  not counted either, for the same reason.
- **What the daemon says first.** A proactive line built from a calendar title or a web
  search is stored as the daemon's own words. Neither the turn that answers it nor a voice
  session opened by it is marked.
- **One yes, two questions.** On voice, one utterance counts as an answer to a held command
  and to a held `desktop` batch. Each still runs only on a confirmed call of its own, so which
  of them the owner meant is the model's judgement.
- **Whose turn.** The next turn of any allowlisted sender counts as the owner's answer. The
  owner is the only user today; see the audit's first point below.
- **The room.** The yes is whoever the microphone hears.
- **Without a local VAD** there is no telling that the owner has begun to speak, so on voice
  nothing is unmarked and no yes counts: after the first read, commands do not run for the
  rest of the session. `desktop` is not offered at all there.

The price: a turn that has read a file, a page or a mail, or has a forward in its window, asks
about every command in it, the owner's own included. With the shell on, `&&` makes one
command of several.

A security audit on 2026-12-30 found three more. **The first and the last are open:**

- **Every allowlisted Telegram sender is the owner.** The gate asks whether the sender
  wrote the message, not which sender it was, so a guest who was let in to talk gets
  every tool the owner gets.
- **`delegate_task` turns the model's words into the owner's.** What a voice model writes
  into it arrives at the text agent as a new owner turn, without whatever the model had
  been reading when it wrote it. A command there now waits for a yes, which can only be given
  in the owner's own conversation: the reply carries the question. The task is still recorded
  as the owner's words, so a later turn reads it, and reflection learns from it, as theirs.
- **The model can change the daemon's own settings, and in mode `full` it needs no shell
  for it.** The admin API on loopback asks for no login, so plain `curl -X PATCH` through
  `run_command` reaches it, unasked on a turn that has read nothing. `write_file` refuses
  `.env` but reaches `data/mcp.json`, `data/persona/learned.md` and `~/.zprofile`, which every shell command then runs, wherever
  they are inside `DAEMON_TOOLS_ROOTS` (the home directory by default). A shell can write
  `.env` as well.

**What reaches reflection**, which turns a day into facts that sit in every later prompt:
a forward does not, and neither does the reply on that turn. What the daemon says on an
owner's turn does, including when it repeats a forward, a mail or a page, and it reads as
the daemon's own words.

A row the mirror lost is rebuilt from the markdown at every start of the daemon, not only by
`daemon reindex`, and the markdown does not carry the mark. The rebuild restores by count, so
what comes back can be a second copy of the day's last record and not the one that was lost.
Nobody can say whose words such a row holds, so it is flagged `reindexed`, reflection leaves
it out, and in the recent window it is replayed in the marked block as "who wrote it is not
known". The price: a day whose rows were rebuilt before it was reflected on teaches nothing
and is marked done, so deleting the database loses the days reflection had not reached. The stored origin stays
the guess it was, because calling the owner's whole history untrusted would be as false. So
a recalled row that was rebuilt still shows that guess.

**A shell reaches what the dedicated tools keep apart.** `osascript` can run JavaScript in
a logged-in Chrome tab when "Allow JavaScript from Apple Events" is on, and can click and
type without the confirmation `desktop` asks for. The other two places in rule 13 are
unchanged: `notify` and `read_page` still run constant scripts.

`DAEMON_TOOLS_ROOTS` bounds the working directory and the file tools, not what a command
opens. That was already so without a shell (`cat` takes any path), and is worth saying
again now that the command line is recommended.

## Measured while building it

`log` is a zsh builtin. macOS disables it in `/etc/zshrc`, which only an interactive
shell reads, so `zsh -lc 'log show …'` answers `zsh:log:1: too many arguments`. The
instruction names `/usr/bin/log`.

Not measured: whether the live voice model now reaches for the command line. That needs
the real session, and it is the claim this decision rests on. Nor whether it asks well when a
command is held, and calls again with the same command after a yes and not after a no.

## What would overturn this

- With the switch on, the voice surface still tells the owner to open a terminal. Then
  the shell was not what was missing, and the risk above is being carried for nothing.
- One command in `daemon tools log` that came from text the daemon read rather than from
  what the owner asked. Then the switch goes, or the shell moves behind a sandbox. That
  log is a table in a file the shell can write, so it is evidence of what went wrong by
  accident, not proof against a command that edits it.

Reverting is the switch: off is the default and is what the argv path has always been.
