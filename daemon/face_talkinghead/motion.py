"""Audio to expression, a chunk at a time, while the audio is still arriving.

Three ONNX networks on the CPU: a distilled HuBERT (two halves) for audio features, a
one-step motion model that turns 80 frames of features into 80 frames of motion, and a
small stitcher that keeps the driven keypoints attached to the source's. Upstream runs
them over a finished recording; `Utterance` runs them over one that is being spoken.

**The streaming shape, and each number in it is measured on the prototype rather than
chosen:**

  * `CHUNK` = 5 frames (200ms). The motion model always reads a full 80-frame window, so
    the window slides 5 frames a step with 75 of history - silence, before the first
    word. A chunk is shown as soon as it exists rather than after the next one has
    re-fused it: that is 200ms sooner, and what fusing buys is a steadier *head*, which
    here comes from the clip and not from the model.
  * `LOOKAHEAD` = 2 frames. The audio features of a frame depend on what follows it;
    with none the mouth closes early on every chunk edge.
  * `CONTEXT` = 100 frames of audio re-read per step. The features are causal enough
    that more changes nothing, and less makes the step's cost grow with the utterance.

So a frame's mouth cannot exist until 280ms of audio past its chunk's start has arrived
plus about 60ms to compute it, which is where the playback delay in
`daemon/voice/conversation.py` comes from.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from daemon.face_talkinghead import FPS
from daemon.face_talkinghead.vendor.audio2motion import Audio2Motion
from daemon.face_talkinghead.vendor.condition_handler import ConditionHandler
from daemon.face_talkinghead.vendor.motion_stitch import MotionStitch

MODEL_RATE = 16_000
HOP = MODEL_RATE // FPS
WINDOW = 80
CHUNK = 5
LOOKAHEAD = 2
CONTEXT = 100
HISTORY = WINDOW - CHUNK

MODELS = (
    "common/defaults.json",
    "common/defaults.npz",
    "web/hubert_body.onnx",
    "web/hubert_out.onnx",
    "web/lmdm.onnx",
    "web/stitch.onnx",
)
"""What this module opens under the models directory."""


def load_defaults(models: Path) -> dict:
    """The settings the networks were tuned with. Upstream's `avatar.load_defaults`,
    reading from a directory instead of its own weights resolver."""
    meta = json.loads((models / "common/defaults.json").read_text(encoding="utf-8"))
    arrays = np.load(models / "common/defaults.npz")

    def build(key: str):
        entry = meta[key]
        if entry["type"] == "array":
            return arrays[key]
        if entry["type"] == "value":
            return entry["value"]
        if entry["type"] == "dict":
            return {name: build(f"{key}.{name}") for name in entry["keys"]}
        return [build(f"{key}.{index}") for index in range(entry["len"])]

    return build("kw")


THREADS = 4
"""How many cores a motion step may use, and it is deliberately not all of them.

Upstream gives these networks every performance core and lets idle threads spin. That is
right for a batch job and wrong beside a renderer on a 40ms budget: a step is ~60ms of
every 200, and the cores it takes are the ones the render worker's Core ML calls and the
JPEG encodes need in the same instant. Four threads, no spinning, still finishes a step
well inside its chunk."""


class Networks:
    """Upstream's `onnx_runtime.Networks`, minus the setup-only extractors.

    Two differences. Paths come from a directory, not from a resolver that downloads.
    And the thread pool is per session (`THREADS`) rather than
    `set_global_thread_pool_sizes`: this process already runs the wake gate's VAD on
    onnxruntime, and a global pool is a setting on *its* sessions too.
    """

    def __init__(self, models: Path) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = THREADS
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self._sessions = {
            name: ort.InferenceSession(
                str(models / "web" / f"{name}.onnx"),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            for name in ("hubert_body", "hubert_out", "lmdm", "stitch")
        }

    def _run(self, name: str, feeds: dict[str, np.ndarray]) -> np.ndarray:
        (value,) = self._sessions[name].run(
            None, {key: np.ascontiguousarray(feed) for key, feed in feeds.items()}
        )
        return np.asarray(value, dtype=np.float32)

    def audio_features(self, wav: np.ndarray, frames: int) -> np.ndarray:
        """`frames` rows of features for 16kHz `wav`. The 400-sample pad and the 50->25Hz
        mean are upstream's, unchanged."""
        padded = np.pad(wav, (0, max(0, frames * HOP + 400 - len(wav)))).astype(
            np.float32, copy=False
        )
        hidden = self._run("hubert_body", {"wav": padded[None]})
        wanted = 2 * frames
        if hidden.shape[1] < wanted:
            hidden = np.concatenate(
                [hidden, np.repeat(hidden[:, -1:], wanted - hidden.shape[1], axis=1)], axis=1
            )
        halved = (
            hidden[:, :wanted].reshape(hidden.shape[0], frames, 2, -1).mean(2, dtype=np.float32)
        )
        return self._run("hubert_out", {"h25": halved})[0]

    def lmdm(self, noise: np.ndarray, kp_cond: np.ndarray, aud_cond: np.ndarray) -> np.ndarray:
        return self._run(
            "lmdm",
            {
                "x": np.asarray(noise, dtype=np.float32),
                "kp_cond": np.asarray(kp_cond, dtype=np.float32),
                "aud_cond": np.asarray(aud_cond, dtype=np.float32),
                "t": np.full((1,), 999, dtype=np.int64),
            },
        )

    def stitch(self, kp_s: np.ndarray, kp_d: np.ndarray) -> np.ndarray:
        return self._run(
            "stitch",
            {
                "kp_s": np.asarray(kp_s, dtype=np.float32).reshape(1, 21, 3),
                "kp_d": np.asarray(kp_d, dtype=np.float32).reshape(1, 21, 3),
            },
        )


class _OneStep:
    """The callable `Audio2Motion` expects, over the one-step ONNX motion model."""

    seq_frames = WINDOW

    def __init__(self, networks: Networks) -> None:
        self._networks = networks
        self._noise = np.random.default_rng(1)

    def setup(self, sampling_timesteps: int) -> None:
        assert sampling_timesteps == 1

    def __call__(
        self, kp_cond: np.ndarray, aud_cond: np.ndarray, sampling_timesteps: int
    ) -> np.ndarray:
        noise = self._noise.standard_normal((1, WINDOW, 265), dtype=np.float32)
        return self._networks.lmdm(noise, kp_cond, aud_cond)


class Motion:
    """The loaded networks, and what is built from them per clip and per utterance."""

    def __init__(self, models: Path, *, resample: Callable[[np.ndarray], np.ndarray]) -> None:
        self._defaults = load_defaults(models)
        self._networks = Networks(models)
        self._resample = resample
        """Voice-rate float32 to 16kHz float32. Handed in because the one this repo has
        lives in `daemon/face_lipsync/audio.py`, and this package imports nothing from
        `daemon/`."""

    def stitcher(self, source: dict[str, np.ndarray], rest: dict[str, np.ndarray]) -> MotionStitch:
        """Source keypoints + a motion frame -> the keypoint pair the renderer warps by.

        Upstream's `Avatar._speech_stitch` for a video source: `is_image_flag=False`
        is what makes it take only `exp` from the motion and everything else - head
        pose, translation, scale - from the clip frame. `d0` is fixed to the rest
        expression rather than left to be the first frame it sees, which for a stream
        that starts in silence would be a closed mouth to measure every later one
        against.
        """
        kw = self._defaults
        stitch = MotionStitch(self._networks.stitch)
        stitch.setup(
            N_d=kw["N_d"],
            use_d_keys=kw["use_d_keys"],
            relative_d=kw["relative_d"],
            drive_eye=kw["drive_eye"],
            delta_eye_arr=kw["delta_eye_arr"],
            delta_eye_open_n=kw["delta_eye_open_n"],
            fade_out_keys=tuple(kw["fade_out_keys"]),
            fade_type=kw["fade_type"],
            flag_stitching=kw["flag_stitching"],
            is_image_flag=False,
            x_s_info=source,
            d0=None,
            ch_info=kw["ch_info"],
            overall_ctrl_info={**kw["overall_ctrl_info"], "pose_gain": 0.0},
        )
        stitch.d0 = rest
        return stitch

    def utterance(self, *, sample_rate: int) -> Utterance:
        return Utterance(self, sample_rate=sample_rate)


class Utterance:
    """One stretch of speech: PCM in as it arrives, motion frames out in order.

    `feed` is called from the event loop and `step` from a worker thread. They share
    one attribute, replaced whole on every feed and read once per step, so there is
    nothing to lock.
    """

    def __init__(self, motion: Motion, *, sample_rate: int) -> None:
        if sample_rate % FPS:
            raise ValueError(f"{sample_rate}Hz does not divide into {FPS} frames a second")
        kw = motion._defaults
        self._motion = motion
        self._per_frame = sample_rate // FPS
        self._pcm = np.zeros(0, dtype=np.float32)
        self._condition = ConditionHandler(
            use_emo=True, use_sc=True, use_eye_open=True, use_eye_ball=True, seq_frames=WINDOW
        )
        self._condition.setup(
            kw["ch_info"], kw["emo"], eye_f0_mode=kw["eye_f0_mode"], ch_info=kw["ch_info"]
        )
        self._a2m = Audio2Motion(_OneStep(motion._networks))
        self._a2m.setup(
            self._condition.x_s_info_0,
            overlap_v2=HISTORY,
            fix_kp_cond=kw["fix_kp_cond"],
            fix_kp_cond_dim=kw["fix_kp_cond_dim"],
            sampling_timesteps=1,
            online_mode=True,
            v_min_max_for_clip=kw["v_min_max_for_clip"],
            smo_k_d=kw["smo_k_d"],
        )
        self._features: np.ndarray | None = None
        self._result: np.ndarray | None = None
        self._chunk = 0

    def feed(self, pcm: np.ndarray) -> None:
        """More audio, float32 in [-1, 1] at the voice rate."""
        self._pcm = np.concatenate([self._pcm, pcm.astype(np.float32, copy=False)])

    @property
    def seconds(self) -> float:
        """How much audio has been fed."""
        return len(self._pcm) / (self._per_frame * FPS)

    @property
    def produced(self) -> int:
        """Motion frames `step` has returned so far."""
        return self._chunk * CHUNK

    def ready(self) -> bool:
        """Whether the audio the next step reads has all arrived."""
        return len(self._pcm) >= (self.produced + CHUNK + LOOKAHEAD) * self._per_frame

    def covered(self) -> bool:
        """Whether every frame of the audio fed so far has motion, plus one chunk of
        the silence after it - which is what brings the mouth back to rest."""
        return self.produced * self._per_frame >= len(self._pcm) + CHUNK * self._per_frame

    def step(self) -> list[dict[str, np.ndarray]]:
        """The next `CHUNK` motion frames. Audio that has not arrived reads as silence,
        so the caller decides whether to wait (`ready`) or to go."""
        pcm = self._pcm
        index = self._chunk * CHUNK
        end = index + WINDOW
        start = 0 if self._chunk == 0 else max(0, end - CONTEXT)
        # Frame coordinates here count the HISTORY frames of silence in front of the
        # utterance, so frame `HISTORY` is the first one with real audio.
        first, last = max(start - HISTORY, 0), end + LOOKAHEAD - HISTORY
        heard = pcm[first * self._per_frame : last * self._per_frame]
        wav = np.zeros((end + LOOKAHEAD - start) * HOP, dtype=np.float32)
        if heard.size:
            voiced = self._motion._resample(heard)
            offset = (max(start, HISTORY) - start) * HOP
            wav[offset : offset + len(voiced)] = voiced[: len(wav) - offset]
        features = self._motion._networks.audio_features(wav, end + LOOKAHEAD - start)
        if self._features is None:
            self._features = np.zeros((WINDOW, features.shape[1]), dtype=np.float32)
        if len(self._features) < end:
            grown = np.zeros((2 * end, self._features.shape[1]), dtype=np.float32)
            grown[: len(self._features)] = self._features
            self._features = grown
        fresh = 0 if self._chunk == 0 else end - CHUNK
        self._features[fresh:end] = features[fresh - start : end - start]
        condition = self._condition(self._features[index:end], index)[None]
        self._result = self._a2m(condition, self._result)
        self._chunk += 1
        return self._a2m.cvt_fmt(self._result[:, -CHUNK:].copy())
