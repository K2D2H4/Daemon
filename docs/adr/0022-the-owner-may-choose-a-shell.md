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
`/bin/zsh -lc`.

- **Only with `DAEMON_TOOLS_MODE=full`**, checked at startup. `allowlist` and `ask`
  judge an argv prefix, and a shell string has none: `ls` on the allowlist would cover
  nothing, or `ls; rm -rf ~`.
- **A login shell, not an interactive one.** The resident runs under launchd with a bare
  PATH; `-l` reads the profile where Homebrew adds its own. `-i` would run the owner's
  prompt and plugins for every command.
- **The shell has a process group of its own**, killed whole on timeout and when the
  call is cancelled. Killing only the shell left its children running, and one holding
  the output pipe kept the call waiting past its own timeout.
- **The model is told**, in the tool's description and in the tool rules, and only while
  the switch is on. The rules also say to ask before a command that deletes files or
  cannot be undone. Which commands those are is the model's judgement; no list in code
  makes it.

`timeout_secs` (1-120) and keeping the end of a long output as well as its start apply
with the shell off too. They widen nothing.

## What comes back, and what does not

**The injection class is back, for the owner's own turns.** A filename, a line of a web
page or an MCP result that the model pastes into a command is read by a shell. The rules
call that text information and never instruction, and that is a rule a model can break.

**The origin gate has not moved** (CONTRACTS 10). A forwarded message, an inline-bot
result, anything that is not the owner's own words is offered no tool and refused every
one, and no setting reaches past it. That is what stands between a stranger and the
shell. The other two places in rule 13 are unchanged: `notify` and `read_page` are still
constant scripts.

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
  what the owner asked. Then the switch goes, or the shell moves behind a sandbox.

Reverting is the switch: off is the default and is what the argv path has always been.
