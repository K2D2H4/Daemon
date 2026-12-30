"""The talking-head face: its cache, its paste, its audio windows and its render loop.

**No model, no weights and no child process.** Core ML has no Linux build and CI is
ubuntu, so the networks and the render worker are driven by hand
(`evals/face_talkinghead_live.py`). What is asserted here is everything around them
that can be wrong without either one noticing: which samples a motion step reads, where
a crop lands, and - the part the owner sees - that the loop puts a mouth on the frames
that have sound, an idle frame on the ones that do not, and never steps backwards.
"""

from __future__ import annotations

import asyncio
import json
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from daemon.app import _build_talkinghead, _talkinghead_loop, _TalkingheadFrames
from daemon.config import Settings
from daemon.face import FaceBus
from daemon.face_lipsync.ring import Slot
from daemon.face_talkinghead import FPS, cache
from daemon.face_talkinghead.paste import CROP, paste

# --- the cache ----------------------------------------------------------------


def _write_clip(directory: Path, count: int = 3) -> None:
    directory.mkdir(parents=True)
    np.save(
        directory / "frames.npy",
        np.arange(count * 4 * 4 * 3, dtype=np.uint8).reshape(count, 4, 4, 3),
    )
    np.save(directory / "volumes.npy", np.zeros((count, 2), dtype=np.float16))
    (directory / "idle.bin").write_bytes(b"aaabbcccc")
    source = {
        key: np.full((count, dim), float(i), dtype=np.float32)
        for i, (key, dim) in enumerate(
            [
                ("pitch", 66),
                ("yaw", 66),
                ("roll", 66),
                ("t", 3),
                ("exp", 63),
                ("scale", 1),
                ("kp", 63),
            ]
        )
    }
    rest = {
        f"rest_{key}": np.zeros((1, dim), dtype=np.float32)
        for key, dim in [
            ("scale", 1),
            ("pitch", 66),
            ("yaw", 66),
            ("roll", 66),
            ("t", 3),
            ("exp", 63),
        ]
    }
    affine = np.tile(np.eye(3, dtype=np.float32), (count, 1, 1))
    np.savez(
        directory / "source.npz",
        **source,
        **rest,
        M=affine,
        idle_offsets=np.array([0, 3, 5, 9], dtype=np.int64),
    )
    (directory / "meta.json").write_text(json.dumps({"fps": 24.0, "size": [4, 4], "frames": count}))


def test_a_prepared_clip_loads_frame_by_frame(tmp_path: Path) -> None:
    _write_clip(tmp_path / "idle2")
    clip = cache.load(tmp_path / "idle2")

    assert (clip.name, len(clip), clip.fps) == ("idle2", 3, 24.0)
    assert [clip.idle_jpeg(k) for k in range(3)] == [b"aaa", b"bb", b"cccc"]
    assert clip.source[1]["t"].shape == (1, 3), "MotionStitch takes each key as (1, dim)"
    assert clip.affine.shape == (3, 2, 3)
    assert clip.rest["exp"].shape == (1, 63)


# --- the paste ----------------------------------------------------------------


def test_a_crop_lands_where_its_affine_puts_it_and_nowhere_else() -> None:
    frame = np.full((300, 300, 3), 10, dtype=np.uint8)
    crop = np.full((CROP, CROP, 3), 200, dtype=np.uint8)
    # The 512px crop at a quarter size, its corner at (100, 60).
    affine = np.array([[0.25, 0.0, 100.0], [0.0, 0.25, 60.0]])

    out = paste(frame, crop, affine)

    assert out[60 + 64, 100 + 64].tolist() == [200, 200, 200], "the middle of the crop is the crop"
    assert out[30, 30].tolist() == [10, 10, 10], "outside it the frame is untouched"
    assert out[60 + 64, 100 + 1, 0] < 100, "the edge is feathered, not a hard rectangle"
    assert frame.max() == 10, "the clip's own frame must not be written to"


def test_a_crop_hanging_off_the_frame_is_clipped_not_an_error() -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    crop = np.full((CROP, CROP, 3), 255, dtype=np.uint8)
    out = paste(frame, crop, np.array([[0.25, 0.0, 40.0], [0.0, 0.25, -64.0]]))
    assert out.shape == frame.shape
    assert out[5, 99, 0] > 200


# --- which samples a motion step reads ----------------------------------------


def _fake_motion(seen: list[np.ndarray]) -> Any:
    """`Motion`'s shape with the networks replaced: features are zeros, and every wav
    handed to the audio network is kept."""

    def audio_features(wav: np.ndarray, frames: int) -> np.ndarray:
        seen.append(wav.copy())
        return np.zeros((frames, 8), dtype=np.float32)

    info = {
        "x_s_info_lst": [
            {
                "pitch": np.zeros((1, 66), np.float32),
                "yaw": np.zeros((1, 66), np.float32),
                "roll": np.zeros((1, 66), np.float32),
                "t": np.zeros((1, 3), np.float32),
                "exp": np.zeros((1, 63), np.float32),
                "scale": np.ones((1, 1), np.float32),
                "kp": np.zeros((1, 63), np.float32),
            }
        ],
        "sc": np.zeros(63, np.float32),
        "eye_open_lst": [np.zeros((1, 2), np.float32)],
        "eye_ball_lst": [np.zeros((1, 6), np.float32)],
    }
    return SimpleNamespace(
        _defaults={
            "ch_info": info,
            "emo": np.zeros((600, 8), np.float32),
            "eye_f0_mode": False,
            "fix_kp_cond": 1,
            "fix_kp_cond_dim": [0, 202],
            "v_min_max_for_clip": None,
            "smo_k_d": 3,
        },
        _networks=SimpleNamespace(
            audio_features=audio_features,
            lmdm=lambda noise, kp_cond, aud_cond: np.zeros((1, 80, 265), np.float32),
        ),
        _resample=lambda pcm: pcm,
    )


def test_the_first_step_reads_the_audio_behind_75_frames_of_silence() -> None:
    pytest.importorskip("scipy")  # the vendored upstream files import it at the top
    from daemon.face_talkinghead.motion import CHUNK, HISTORY, HOP, LOOKAHEAD, WINDOW, Utterance

    seen: list[np.ndarray] = []
    utterance = Utterance(_fake_motion(seen), sample_rate=16_000)
    voice = np.arange(1, 1 + 30 * HOP, dtype=np.float32)
    assert not utterance.ready(), "nothing has been fed"
    utterance.feed(voice[: (CHUNK + LOOKAHEAD) * HOP - 1])
    assert not utterance.ready(), "one sample short of the chunk and its lookahead"
    utterance.feed(voice[(CHUNK + LOOKAHEAD) * HOP - 1 :])
    assert utterance.ready()

    frames = utterance.step()

    assert len(frames) == CHUNK and utterance.produced == CHUNK
    (wav,) = seen
    assert len(wav) == (WINDOW + LOOKAHEAD) * HOP
    assert not wav[: HISTORY * HOP].any(), "the history before the first word is silence"
    heard = wav[HISTORY * HOP :]
    assert np.array_equal(heard, voice[: len(heard)]), "the voice starts exactly on frame 0"


def test_an_utterance_is_covered_one_chunk_of_silence_after_its_audio() -> None:
    pytest.importorskip("scipy")  # the vendored upstream files import it at the top
    from daemon.face_talkinghead.motion import CHUNK, HOP, Utterance

    utterance = Utterance(_fake_motion([]), sample_rate=16_000)
    utterance.feed(np.ones(8 * HOP, dtype=np.float32))  # 8 frames of audio
    steps = 0
    while not utterance.covered():
        utterance.step()
        steps += 1
    # 8 frames of sound + 5 of silence = 13, which the third chunk of five reaches.
    assert steps == 3 and utterance.produced == 3 * CHUNK


# --- how the render worker is started ----------------------------------------


def test_the_worker_imports_the_running_package_not_one_in_the_working_directory(
    tmp_path: Path,
) -> None:
    """The resident runs from the owner's checkout, which has a `daemon/` of its own.
    v0.1.90's child imported that one and found no `face_talkinghead` in it."""
    import subprocess

    import daemon
    from daemon.face_talkinghead.worker import INTERPRETER

    (tmp_path / "daemon").mkdir()
    (tmp_path / "daemon" / "__init__.py").write_text("")
    found = subprocess.run(
        [*INTERPRETER, "-c", "import daemon; print(daemon.__file__)"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert Path(found.stdout.strip()) == Path(daemon.__file__)


# --- the assembly --------------------------------------------------------------


def _settings(data_dir: Path, **changes: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "provider": "ollama",
        "data_dir": data_dir,
        "face_lipsync_enabled": True,
        "face_lipsync_engine": "talkinghead",
    }
    return Settings(**{**values, **changes})


async def test_the_engine_is_absent_without_its_files_and_says_so(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("INFO"):
        assert _build_talkinghead(_settings(tmp_path), FaceBus()) is None
    assert "talking-head" in caplog.text, "an absent engine has to say what is missing"


async def test_the_switch_being_off_builds_nothing(tmp_path: Path) -> None:
    assert _build_talkinghead(_settings(tmp_path, face_lipsync_enabled=False), FaceBus()) is None


# --- the render loop -----------------------------------------------------------


class _FakeClip:
    """Four frames. An idle frame is the bytes `idle<k>`, so a test can tell an idle
    frame from a rendered one (a real JPEG) and one clip frame from the next."""

    fps = 24.0

    def __init__(self, name: str) -> None:
        self.name = name
        self.frames = np.zeros((4, 64, 64, 3), dtype=np.uint8)
        self.affine = np.tile(np.array([[0.1, 0.0, 4.0], [0.0, 0.1, 4.0]]), (4, 1, 1))
        self.source = [{"k": k} for k in range(4)]
        self.rest = {"exp": np.zeros((1, 63), np.float32)}
        self.volumes = Path("unused")

    def __len__(self) -> int:
        return 4

    def idle_jpeg(self, index: int) -> bytes:
        return f"idle{index}".encode()


class _FakeUtterance:
    """Motion for whatever audio it has been fed, instantly: frame `m`'s `exp` is `m`."""

    def __init__(self, per_frame: int) -> None:
        self._per_frame = per_frame
        self._samples = 0
        self.produced = 0

    def feed(self, pcm: np.ndarray) -> None:
        self._samples += len(pcm)

    @property
    def seconds(self) -> float:
        return self._samples / (self._per_frame * FPS)

    def ready(self) -> bool:
        return self._samples >= (self.produced + 7) * self._per_frame

    def covered(self) -> bool:
        return self.produced * self._per_frame >= self._samples + 5 * self._per_frame

    def step(self) -> list[dict[str, Any]]:
        frames = [{"exp": np.full((1, 63), float(self.produced + i), np.float32)} for i in range(5)]
        self.produced += 5
        return frames


class _FakeRenderer:
    """Records the expression each rendered frame was drawn with."""

    def __init__(self) -> None:
        self.drawn: list[float] = []

    def render(
        self, frames: list[tuple[str, int]], kp_s: np.ndarray, kp_d: np.ndarray
    ) -> np.ndarray:
        self.drawn.extend(float(value) for value in kp_d[:, 0, 0])
        return np.full((len(frames), CROP, CROP, 3), 128, dtype=np.uint8)


def _stitch(source: dict[str, Any], mouth: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    # The expression's first value rides through to the renderer as the "keypoints".
    return np.zeros((1, 21, 3), np.float32), np.full((1, 21, 3), mouth["exp"][0, 0], np.float32)


async def test_speech_puts_mouths_on_the_face_and_silence_puts_the_idle_frames_back() -> None:
    """One utterance through the real loop, with the model and the worker faked.

    Half a second of sound, heard 0.3s after it arrives - what the voice path's delay
    produces. Before it and after it the slot holds pre-rendered idle frames; while it
    plays, rendered ones, drawn with motion frames that only ever move forward.
    """
    rate = 24_000
    face = FaceBus()
    clip = _FakeClip("idle2")
    frames = _TalkingheadFrames(Slot(), "idle2")
    queued: deque[tuple[bytes, float]] = deque()
    heard = asyncio.Event()
    renderer = _FakeRenderer()
    motion = SimpleNamespace(utterance=lambda sample_rate: _FakeUtterance(sample_rate // FPS))
    loop = asyncio.get_running_loop()
    task = asyncio.create_task(
        _talkinghead_loop(
            face,
            frames,
            queued,
            heard,
            {"idle2": clip},
            motion,
            {"idle2": _stitch},
            renderer,
            first="idle2",
            sample_rate=rate,
        )
    )
    seen: list[tuple[float, bytes]] = []

    async def watch() -> None:
        while True:
            frame = frames.get()
            if frame is not None and (not seen or seen[-1][1] is not frame):
                seen.append((loop.time(), frame))
            await asyncio.sleep(0.005)

    watching = asyncio.create_task(watch())
    try:
        await asyncio.sleep(0.5)
        before = len(seen)
        audible = loop.time() + 0.3
        face.set_activity("speaking")
        queued.append((b"\x00\x00" * (rate // 2), audible))
        heard.set()
        await asyncio.sleep(0.3 + 0.5)
        face.set_activity("idle")
        await asyncio.sleep(1.2)
    finally:
        task.cancel()
        watching.cancel()
        await asyncio.gather(task, watching, return_exceptions=True)

    assert not frames.failed
    assert before >= 3 and all(frame.startswith(b"idle") for _at, frame in seen[:before]), (
        "with nothing said, the face is the pre-rendered idle frames"
    )
    spoken = [at for at, frame in seen if frame.startswith(b"\xff\xd8")]
    assert spoken, "no rendered frame ever reached the slot"
    assert spoken[0] >= audible - 0.3, "a mouth was drawn before there was any audio"
    assert spoken[-1] <= audible + 0.5 + 1.0, "the face never went back to its idle frames"
    assert seen[-1][1].startswith(b"idle"), "after the answer the idle frames take over again"
    moving = [value for value in renderer.drawn if value > 0]
    # Up to the last frame spoken. What follows it is the release, which eases the
    # expression back down to rest on purpose.
    rising = moving[: moving.index(max(moving)) + 1]
    assert rising == sorted(rising), "the mouth stepped backwards"
    assert moving[-1] < max(moving), "the mouth snapped shut instead of easing to rest"
    assert max(moving) >= 12, "the mouth stopped before the sound did"
