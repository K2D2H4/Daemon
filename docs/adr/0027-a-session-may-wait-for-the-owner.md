# 0027 — A session may wait for the owner

**Status:** accepted · 2026-12-31 · behind `DAEMON_VOICE_STANDBY`, off by default ·
narrows "nothing is open until the wake word" ([PLAN](../PLAN.md) 6.5) ·
amended the same day where [0028](0028-memory-is-written-in-the-conversation.md) met it:
what leaves the machine now includes the standing instructions and the facts

## Context

The owner: calling her is still a little slow. Read off the resident's log for 29 wake
rounds, median from the wake word: chime 0.69 s, `setupComplete` 1.05 s, first reply
1.78 s. The handshake already overlaps the audio engine, so what is left of it can only go
by having happened earlier.

Two other ways to shorten it were set aside:

- **A recorded "응?" played at once.** The owner refused it: it is not her answering.
- **An audio engine kept built.** Measured on the owner's Mac: while a stopped engine with
  voice processing on exists, the wake gate's own microphone reads about 1/100 of its level
  (7 of 7, against 0 of 6 with it closed; bypassing it changes nothing). Switching voice
  processing off while it waits restores the gate, and then saves 0.08 s of chime (0.53 s
  against 0.61 s, 8 each, ranges overlapping). Switching it on *is* the cost.

## Decision

`daemon/voice/standby.py` keeps one session set up and silent between conversations, and
the wake round takes it.

- **What leaves the machine before the wake word:** what every session is opened with,
  and 100 ms of digital silence a minute. That is the persona, the tool list and - since
  0028 put them in the instruction, so that "요체로" holds out loud from the first word -
  **the standing instructions and the facts**. No microphone audio, nothing a search
  found, no time, no conversation. The silence is there because the server ends a session
  that is sent nothing after about 120 s (3 of 3, close code 1008).
- **It is taken only if it is what a new one would be.** The setup is assembled again at
  the wake word and compared; an edited persona, a changed tool list, or an instruction or
  a fact that was given, changed or ended while it waited opens a fresh one. The facts sit
  between markers with a nonce drawn per read, so what is compared is the instruction with
  the nonce left out (`Companion.standing_opening`). The same comparison is made each
  minute it waits, so a memory saved meanwhile replaces it before the wake word.
- **It is not a conversation.** It has no session id, nothing is recorded or settled on
  its account, and `open_voice` does not name it: all of that begins when a conversation
  takes it.
- **Any doubt dials instead**: the Mac slept, the ping went unanswered, none was ready.
- Replaced every 8 minutes; not opened during a conversation, nor until the Mac has been
  awake for 30 s.
- Gemini only. OpenAI Realtime has not been measured idle.

## Consequences

- PLAN 6.5 reasoned from a session that bills per minute it is open. Google's pricing page
  says a Live session is charged per turn for the tokens in its context, and a waiting
  session has no turns. **Whether an idle one is free is not stated anywhere we found**, so
  this is off by default and every open is logged with a running count to read a bill
  against. The wake gate stays: it decides when *audio* leaves the machine.
- Up to about 180 sessions a day on a Mac that never sleeps, some 70-80 KB each.
- The process holds one open socket and one key-redaction log filter while it waits.

## What would change our mind

A bill that grows with the open count, or the provider limiting sessions that are open and
unused. The owner not wanting the facts sent before she is called: a session that waits
would then be opened without them and handed them at the wake word, as context.
