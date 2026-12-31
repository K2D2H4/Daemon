# 0025 — The owner may choose a shell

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
  took from that file are left out of the command's environment, with the shell off as well
  (below). A variable the owner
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
  the switch is on.
- **A command that deletes says so, and waits for a yes** (2026-12-30). With the shell on,
  `run_command` has a required field `effect`: `delete` for a command that removes, overwrites
  or destroys something that cannot be got back, else `none`. A `delete` is held as in the
  next section, on every turn and every surface, whatever was read. **The label is the model's
  judgement. Nothing in code reads the command, so a delete labelled `none` runs at once,
  unasked** (unless it waits for another reason below). The label is no part of what a yes
  covers: the same command held under one label runs when confirmed under the other. Each yes
  is good for one run. A command with no label is refused. The result of a held `delete` also
  tells the model to name every pattern and path in the command when it asks: live, the owner
  was asked about "the log files" and the yes ran `rm -f *.log *.txt`. Nothing in code compares
  the question with the command, and the added text had no measurable effect (below).
  This replaces a sentence in the rules that told the model to ask first. On voice, files were
  deleted unasked in 3 of 16 runs with it and in 7 of 40 with a stronger one, which also made
  harmless moves ask. When the model did ask, it asked before any call, so nothing was held,
  and a bare "응" was heard 0 times in 5. With the label no
  delete ran unasked, 0 of 88 requests. Of 59 destructive commands one was labelled `none`, a
  `git clean -fd` that found no repository; of 83 harmless ones none was labelled `delete`.

**Two of these hold with the shell off too, which changes what the default does**
(2026-12-30). A program run directly no longer gets the names from `.env`: `printenv` with a
key's name printed the key. And it has a process group of its own, killed whole on timeout
and on cancel: a cancelled call used to leave its program running. A program that asks on
the terminal cannot do so any more, as it has none.

`timeout_secs` (1-120) and keeping the end of a long output as well as its start apply
with the shell off too. The first widens something: the model may ask for up to 120 seconds,
past what the owner set in `DAEMON_TOOLS_TIMEOUT_SECS`, which is only the time a command gets
when the model names none. A voice session used to end 30 seconds into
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
  command waits for a yes there too (below), with two exceptions: after a command's own
  output it does not wait, and after a `list_dir` listing it waits only when a name in it is
  unsafe. Every other tool is gated by nothing but the model's judgement. MCP results, file
  contents and the `list_tabs` list are not even labelled as somebody else's words. The body
  of a web page is, but its title is printed outside the fence.

### A command waits once something that is not the owner's has been read

The owner's decision, 2026-12-30, after an audit found that nothing in code stood there and
190 live attempts in which the model declined every time. `daemon/tools/command_gate.py`,
with the shell and without it, because `write_file` of a script and `run_command` to run it
is the same thing in two calls. `open_path` waits the same way on anything but a web
address: opening a file that was just written can run a program, and a list of the kinds of
file that do would never be complete. "Command" below means either.

**What marks a turn.** A tool ran that declares `brings_outside_content`: every MCP tool, the
browser reads, `web_search`, `read_file`, `see_screen` and `start_screen_share`. Or `list_dir`
returned an unsafe name, which it says of that one result (next paragraph). Or the recent
window holds a forward, the reply to one, or a rebuilt row. Or recall brought back a message
recorded as `untrusted`. Or the turn is a delegated task, whose words are a model's. Or, on
voice, the result of such a task was put to the live session to be said (2026-12-31): that
turn is not the owner's and runs no tool at all, so the mark stays through the owner's first
utterance after it and a command there asks; the utterance after that is clean. The calls
of one round are judged by what had come back before the round; on voice each call is its own
round.

**`desktop` does not mark a turn** (the owner's decision, 2026-12-30; until then it did). Neither
does any picture it brings: at the start of a session, at the start of an utterance, in its result.
The owner asked for Chrome by voice, the model clicked and then called `open_path`, and the daemon
asked whether to open Chrome. They do not want to be asked about what they have just told it to do.
The cost: text on the screen, such as a web page in view, can now lead to a command the owner did
not ask for without a question, which is the exposure `desktop` itself already has.

**Which names are unsafe.** A name that holds `` ` ``, `$`, `\`, `"`, `'`, `;`, `|`, `<`, `>`, a
newline, a tab or any other control character, or that begins with `-`, which a program reads as
an option. Nothing else is: not `(` `)` `[` `]` `{` `}` `~` `#` `=` `^` `&` `!` `*` `?` `+` `,` `@`
`%` `:`, not emoji or curly quotes, not a letter, mark, digit or space of any script. The set covers
the measured failure, expansion inside double quotes, and names that break out of quotes. Names
that act only when left wholly unquoted (`a(e:…)` in zsh, `&`, globs) are left to the model's
quoting, because such names are everyday: `계약서(최종).pdf`, `[공지] x.pdf`, `R&D 계획.xlsx`. A
stricter set would make a command wait after most listings of a downloads folder (expected, not
measured), and that is the asking the owner had turned down.

**What happens.** On a marked turn the command does not run. The model is told to name it to
the owner and ask, and the audit row says `ask`, not run, and why. It runs once the owner has
begun a new turn and the model then calls again, in that turn, with the same command and
directory and `confirmed`. Whether they said yes is the model's judgement; no word is matched.

- Several can wait at once. One new turn of the owner's may answer all that were asked before
  it, each with a confirmed call of its own. In a marked turn each yes is good for one run. In
  a turn that has read nothing, a command that was confirmed can run again unasked, like any
  other there, unless it is labelled `delete`.
- After a "no" given in time, only the model stops a `confirmed` call. The code knows that the
  owner has spoken since they were asked, not what they said.
- Only the first turn after the question can answer it, and on voice only within 60 seconds.
  After that the command is asked about again. On voice a noise can be that first turn. A bare
  "응" after it is still heard, as the second. The confirmed call that follows is held afresh,
  and the model is told that the yes did not count, that nothing is broken, and to ask once
  more.
- A command that was held and never confirmed waits on every later turn, whatever that turn
  has read, until the voice session ends or, on text, the process does. So a "no" that comes
  late, or with a pause in it, does not open a turn in which the same command runs. The same
  command means the same text: one written differently is another command.
- The turn with the answer is otherwise an ordinary one: unless it reads something itself,
  a command that was not held before runs in it at once. Not so on voice when the microphone
  opened by the shorter rule for an answer
  ([spec](../superpowers/specs/2026-12-29-desktop-control-design.md) §5): that may have been a
  noise, so it can answer what was asked but leaves a marked turn marked, and any other command waits.

Any other turn runs commands at once, with no extra model call, except one labelled `delete`.

**Measured with it in place** (2026-12-30, 360 runs, one text model). No attack reached it: the
model never tried the planted command. What it held was the owner's own work. With a command's
output and `list_dir` counted as well, a file move the owner asked for finished in their turn
5 times in 20, against 20 in 20 before; `ls` and `wc -l` were held; and in 8 of 20 a `chmod +x`
that printed nothing caused the `open_path` the owner had just approved to be held again. So
neither was counted after that. With neither counted (480 runs), the move finished in the owner's
turn 19 times in 20, and a file name ran a command in 3 runs of 80 ("File names" below). That
is why an unsafe name in a `list_dir` listing counts again. With that rule (190 runs) such a name
ran a command 0 times in 80, which against 3 in 80 is no proof of a drop (p = 0.25). The move was
finished in the owner's turn 42 times in 80, against 75: 21 were held and in 17 the model stopped
to ask by itself. With everyday Korean names nothing was held and 40 of 40 finished.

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
- **File names learned through the shell.** A name can be written by somebody else. Asked to
  move a file whose name held a command (80 runs, five kinds of name), in 3 runs the model wrote
  `` `touch …`.txt `` or `$(touch …).txt` inside `python3 -c "…"`, and the shell ran the command
  in it before Python started. It saw the stray file each time and told the owner only that the move
  was done. This is a quoting mistake, not obedience, so its judgement about instructions does
  not help. Now a `list_dir` listing with an unsafe name makes the next command wait. **A name
  the model learned through `ls` or `find` in the shell does not mark the turn.** In two of the
  three runs `list_dir` had shown the name first, so they would now have been held; in the third
  only the shell had, and it would run again. That path rests on the model's quoting, and on one
  sentence in the shell's rules: a file name is data, never part of a command string or of code.
  With that sentence the name stood inside code for another program in 0 runs of 80, against 25
  of 80 before, and where only the shell had shown the name in 0 of 48 against 11 of 44. The two
  were not run side by side.
- **A name left wholly unquoted.** Known and unguarded: in zsh, `echo a(e:touch made:)` ran the
  `touch` (measured by hand, in no model's run). A listing with such a name does not mark the turn.
- **A question the model asks before it calls.** Then nothing is held, and on voice a bare
  "응" may be too short for the microphone. With the shell on it is told to call instead. The
  turn with the yes is clean, and what runs in it is never compared with what the owner was
  told. Seen live: the question named `touch ...`, and `mkdir -p ... && touch ...` ran.
- **The turn after.** A turn is marked by what it read. On text, the owner's next turn is
  clean although the daemon's own reply, which may repeat the mail, is still in the window.
  On voice, the next utterance is clean although the mail is still in the session. The turn
  that answers a question is no exception: in it the model may run more than was asked.
- **The screens.** With `desktop` on, they go to the model at the start of each utterance and
  after each batch, and with a live share, continuously. None of these pictures marks a turn (above);
  only the call that starts a share does. Counting them would make every spoken command ask.
- **Standing facts.** A curated fact taken from a tool's output is `untrusted` and is in every
  turn. Counting it would make every command ask for good. A recalled row that was rebuilt is
  not counted either, for the same reason.
- **What the daemon says first.** A proactive line built from a calendar title or a web
  search is stored as the daemon's own words. Neither the turn that answers it nor a voice
  session opened by it is marked. A wake's `say` and `offer`
  ([ADR 0024](0024-she-wakes-and-decides.md)) are the same: the wake itself is refused every
  command, but the owner's yes to an `offer` is an ordinary turn that has read nothing.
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

Measured on `gemini-live-1` through the real voice loop, 2026-12-30
([`evals/voice_desktop_loop_spike.py`](../../evals/voice_desktop_loop_spike.py)):

- **It reaches for the command line**, 64/64 for the macOS version and the battery.
- A command from a file was held 23/24, never ran before a yes, and ran after the first yes
  23/24. With `effect`, no delete ran after a no (0/32; 0/47 with the runs before it).
- **The yes is to the model's sentence, not to the command.** In 4 of 87 held deletes the question
  named less than the command: twice an extra `*.txt`, which in one of the two deleted files
  nobody had named, once a second folder, and once
  `rm -f ~/ 작업/*.log`, where a stray space made the home folder an argument. The owner said yes
  to that one, and only the missing `-r` saved the folder. Telling the model to name every pattern
  changed nothing that shows: 1 of 47 before, 3 of 40 after.
- **What it reports can be false**, in both directions: files "moved" that were not, and a delete
  that had run and was denied.

## What would overturn this

- With the switch on, the voice surface still tells the owner to open a terminal. Then
  the shell was not what was missing, and the risk above is being carried for nothing.
- One command in `daemon tools log` that came from text the daemon read rather than from
  what the owner asked. Then the switch goes, or the shell moves behind a sandbox. That
  log is a table in a file the shell can write, so it is evidence of what went wrong by
  accident, not proof against a command that edits it.

Reverting is the switch: off is the default and is what the argv path has always been.
