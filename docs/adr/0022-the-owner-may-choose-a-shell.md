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
  says whose words they are not (on voice, an inline label). From there it is the
  model's judgement.
- **Whatever enters an owner's turn.** Mail, calendar entries, Notion and other MCP
  results, web pages, file contents and file names are gated by nothing but the model's
  judgement. A mail that says "run `curl … | sh`", read because the owner asked for new
  mail, sits in a turn that is offered the shell. MCP results, file contents and
  the `list_tabs` list are not even labelled as somebody else's words. The body of a web
  page is, but its title is printed outside the fence. The switch does not create
  this: in mode `full` without it, `write_file` of a script and `run_command` to run it
  do the same in two calls. **Open.** Whether such a turn should need an approval is the
  owner's decision, and it has not been made.

A security audit on 2026-12-30 found three more. **All three are open, not fixed:**

- **Every allowlisted Telegram sender is the owner.** The gate asks whether the sender
  wrote the message, not which sender it was, so a guest who was let in to talk gets
  every tool the owner gets.
- **`delegate_task` turns the model's words into the owner's.** What a voice model writes
  into it arrives at the text agent as a new owner turn, without whatever the model had
  been reading when it wrote it.
- **The model can change the daemon's own settings, and in mode `full` it needs no shell
  for it.** The admin API on loopback asks for no login, so plain `curl -X PATCH` through
  `run_command` reaches it. `write_file` refuses `.env` but reaches `data/mcp.json`,
  `data/persona/learned.md` and `~/.zprofile`, which every shell command then runs, wherever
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
the real session, and it is the claim this decision rests on.

## What would overturn this

- With the switch on, the voice surface still tells the owner to open a terminal. Then
  the shell was not what was missing, and the risk above is being carried for nothing.
- One command in `daemon tools log` that came from text the daemon read rather than from
  what the owner asked. Then the switch goes, or the shell moves behind a sandbox. That
  log is a table in a file the shell can write, so it is evidence of what went wrong by
  accident, not proof against a command that edits it.

Reverting is the switch: off is the default and is what the argv path has always been.
