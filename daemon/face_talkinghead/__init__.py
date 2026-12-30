"""The talking-head mouth: a clip passed through a small face model, driven by audio.

The lip-sync engine, behind `DAEMON_FACE_LIPSYNC_ENABLED`. It re-renders the whole
face crop from the clip's own appearance and head pose and takes only the
**expression** from the audio - so a clip keeps its hair, hands and head motion, and
can be spoken over while it plays. (It replaced a MuseTalk engine that repainted a
mouth-sized patch of each frame; that one is in the history up to v0.1.91.)

**Imports nothing from `daemon/`** (CONTRACTS 4), and only `daemon/app.py` imports it.

What runs where:

  * `motion.py` - audio to expression, in this process: three ONNX networks on the CPU.
  * `worker.py` - the renderer, in a **child process**. Core ML's `predict` holds the
    GIL for the whole call, so in-process it stalls the event loop and the audio
    features alike; measured on the prototype, a thread gave no overlap at all and a
    process made the loop real time. The daemon starts it and it exits with the
    daemon ([ADR 0023](../../docs/adr/0023-the-renderer-is-a-child-process.md)).
  * `paste.py` - the rendered 512px crop back into the 1080x1620 frame.
  * `cache.py` - what `evals/face_talkinghead_prepare.py` wrote for one clip.

The networks and the code under `vendor/` are Ampixa's `talkinghead` (Apache-2.0),
itself a distilled derivative of Ditto and LivePortrait; `vendor/NOTICE` says which.
"""

from __future__ import annotations

FPS = 25
"""The rate the motion model was trained at, and so the rate this engine publishes at.

The clips are 24fps. One clip frame is shown per published frame, so a clip plays 4%
fast; resampling the motion to 24 instead would put a fractional audio hop under every
frame. Upstream makes the same choice and says so when it loads a 24fps video."""
