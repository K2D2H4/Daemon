# 0023 — The talking-head renderer is a child process

**Status:** accepted · 2026-12-29 · scopes [0002](0002-one-process-sqlite-markdown.md)

## Context

[CONTRACTS](../CONTRACTS.md) non-negotiable 9 says one process and no separate
worker, and [ADR 0002](0002-one-process-sqlite-markdown.md) is why: every extra
service is something the owner has to install, keep running and debug, and a
companion that needs a broker to say good morning is not self-hosted in any sense
that matters. `daemon/face_lipsync` was built inside that rule on purpose - its
render loop says "in-process, not a subprocess".

The second face engine (`daemon/face_talkinghead`) cannot be. Its renderer is two
Core ML models, and Core ML's `predict` holds the Python GIL for the whole call:
about 35ms of every 40ms frame. Inside the daemon that is not a slow thread, it is
a stopped interpreter - the event loop that carries the voice websocket, the audio
features the next mouth is computed from, and the JPEG encodes all wait for it.
Measured on the prototype (M4 Max, the owner's `amused` clip, a real
gemini-live-1 answer):

| arrangement | result |
|---|---|
| renderer on a thread in the same process | no overlap at all with the compositing thread; the frame cost stays the sum of both and exceeds 40ms |
| renderer in a child process | render 33-35ms a frame beside 7ms of paste and JPEG in the parent; 25fps holds |

Upstream reached the same place from the other side - it moved its *compositor*
out of the process for this reason and says so in its source.

## Decision

The renderer, and only the renderer, runs in a child process the daemon owns:

- **Started by the daemon** (`daemon/face_talkinghead/worker.py:RenderWorker`), with
  the daemon's own interpreter, only when
  `DAEMON_FACE_LIPSYNC_ENGINE=talkinghead` is assembled. Nothing to install, no
  unit file, no port: one unix socket in a directory only this user can enter.
- **It cannot outlive the daemon.** It serves one connection and exits when that
  connection ends, which is what the daemon dying - cleanly or not - looks like
  from its side.
- **It holds no state that matters.** A copy of each clip's appearance volumes,
  read from the cache, and two models. Kill it and the face falls back to its clips;
  nothing is lost.
- **It is not a worker in rule 9's sense.** No queue, no schedule, no job that
  survives a restart. It is one function call that happens to need its own GIL.
  Background work still runs on the in-process APScheduler.

Rule 9 now names this as its one exception, next to the two it already lived with
unstated: the Ollama the daemon starts for embeddings (`daemon/ollama_process.py`)
and stdio MCP servers.

## Consequences

- A second Python process while the engine is on, with Core ML and its imports in
  it. Its resident size is the cost of the feature and belongs in
  `daemon/MEASURED.md` once measured on the resident.
- Frames cross a socket: 786KB of pixels per frame out, a few hundred bytes of
  keypoints in. At 25fps that is 20MB/s over a local socket, which is not where
  the time goes.
- A crashed worker is an `EOFError` in the render loop, which latches the face
  back onto its clips and logs once. It is not restarted: a renderer that died
  once at 25Hz will die again, and the pre-rendered clips are a face.
- MuseTalk stays in-process and stays the default. This is not a licence to move
  that out too.

## What would change our mind

A Core ML binding whose `predict` releases the GIL - then the thread arrangement
is worth measuring again and the process should go if it holds 25fps. Or a second
thing asking for its own process: this is an exception for one call with a
measured reason, and a second request means the rule needs rethinking rather than
another entry.
