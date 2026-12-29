"""One prepared clip, as `evals/face_talkinghead_prepare.py` wrote it."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARTEFACTS = ("frames.npy", "volumes.npy", "source.npz", "idle.bin", "meta.json")
"""All five, or the directory is not a clip."""

SOURCE_KEYS = ("pitch", "yaw", "roll", "t", "exp", "scale", "kp")
MOTION_KEYS = ("scale", "pitch", "yaw", "roll", "t", "exp")


@dataclass(frozen=True, slots=True)
class Clip:
    name: str

    fps: float
    """The rate the clip's own mp4 plays at, which is not the rate these frames are
    shown at (`daemon.face_talkinghead.FPS`). Only for telling a page where in that
    mp4 a frame is."""

    frames: np.ndarray
    """`(n, h, w, 3)` uint8 BGR, memory-mapped."""

    volumes: Path
    """Where the appearance volumes are. Only the render worker opens them: they are
    4.2MB a frame and this process never reads one."""

    source: list[dict[str, np.ndarray]]
    """Per frame, the source keypoints `MotionStitch` takes, each `(1, dim)`."""

    affine: np.ndarray
    """`(n, 2, 3)`: the 512px crop into frame pixels."""

    rest: dict[str, np.ndarray]
    """The expression every mouth is measured against, and the one the idle frames were
    rendered with."""

    idle: np.ndarray
    idle_offsets: np.ndarray

    def __len__(self) -> int:
        return len(self.source)

    def idle_jpeg(self, index: int) -> bytes:
        """Frame `index` with the mouth at rest, already rendered and encoded."""
        return self.idle[self.idle_offsets[index] : self.idle_offsets[index + 1]].tobytes()


def load(directory: Path) -> Clip:
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    with np.load(directory / "source.npz") as archive:
        data = {key: archive[key] for key in archive.files}
    count = int(meta["frames"])
    return Clip(
        name=directory.name,
        fps=float(meta["fps"]),
        frames=np.load(directory / "frames.npy", mmap_mode="r"),
        volumes=directory / "volumes.npy",
        source=[{key: data[key][k : k + 1] for key in SOURCE_KEYS} for k in range(count)],
        affine=np.ascontiguousarray(data["M"][:, :2, :], dtype=np.float64),
        rest={key: data[f"rest_{key}"] for key in MOTION_KEYS},
        idle=np.memmap(directory / "idle.bin", dtype=np.uint8, mode="r"),
        idle_offsets=data["idle_offsets"],
    )
