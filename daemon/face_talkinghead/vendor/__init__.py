"""Third-party source vendored verbatim. Nothing in here is ours to edit.

Four files from Ampixa's `talkinghead` (https://github.com/Ampixa/talkinghead,
Apache-2.0, commit 7200e67e3522fb4875bd64d3024d58872ad36445), byte for byte, with its
`LICENSE` and `NOTICE` beside them:

  * `motion_stitch.py`, `audio2motion.py`, `condition_handler.py`, `get_mask.py` -
    `ampixa_talkinghead/ops/` upstream.

Vendored because the package is not on PyPI and importing the whole of it drags in
mediapipe, librosa and imageio for a setup step the daemon never runs
(`evals/face_talkinghead_prepare.py` does, in its own interpreter). The same rule as
`daemon/face_lipsync/vendor/`: patching a copy makes it unverifiable against its
source, so adaptations live in the modules that call in here.
"""
