"""The renderer, in its own process, and the handle the daemon holds on it.

Two Core ML models: a warp of the clip frame's appearance volume by a keypoint pair,
and a decoder from the warped features to a 512px image. Core ML's `predict` holds the
GIL for the whole call, so run inside the daemon it would stop the event loop for 35ms
in every 40 - see ADR 0023 for why that is the one thing here allowed its own process.

    python -m daemon.face_talkinghead.worker <socket>      # only ever by `RenderWorker`

**It cannot outlive the daemon.** It is this process's child, it serves one connection,
and the end of that connection - a clean `close`, or the daemon dying any way at all -
is its exit. Nothing is installed, nothing listens on a port, and the socket lives in a
directory only this user can enter.

Protocol, pickled over the connection: `("clip", name, volumes_path)` once per clip,
answered `True`; `("render", [(name, frame), ...], kp_s, kp_d)` answered with
`(batch, 512, 512, 3)` uint8 RGB as raw bytes.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import tempfile
from multiprocessing.connection import Client, Connection, answer_challenge, deliver_challenge
from pathlib import Path

import numpy as np

MODELS = ("coreml/warp.mlpackage", "coreml/decoder.mlpackage", "coreml/decoder_ref.npz")
"""What the worker opens under the models directory."""

MIN_PSNR = 40.0
"""Upstream's bar for the decoder on the Neural Engine: on its M4 Pro the output is
51dB against the PyTorch reference, and on an M3 Pro it is 22dB - a wrong picture, not
a slow one. So the unit is checked rather than assumed."""

CROP = 512
START_TIMEOUT = 30.0
"""For the worker to connect, which it does before it loads anything. Loading has no
timeout of its own - Core ML compiles both packages the first time on a machine - and
needs none: a worker that dies while loading closes the connection, and that raises."""


class _Models:
    def __init__(self, models: Path) -> None:
        import coremltools as ct

        self._warp = ct.models.MLModel(
            str(models / "coreml/warp.mlpackage"), compute_units=ct.ComputeUnit.ALL
        )
        with np.load(models / "coreml/decoder_ref.npz") as reference:
            probe = (
                np.random.default_rng(int(reference["seed"]))
                .standard_normal((1, 256, 64, 64))
                .astype(np.float32)
            )
            expected = reference["img"].astype(np.float32)
        rejected = []
        for units in (ct.ComputeUnit.CPU_AND_NE, ct.ComputeUnit.ALL, ct.ComputeUnit.CPU_AND_GPU):
            decoder = ct.models.MLModel(
                str(models / "coreml/decoder.mlpackage"), compute_units=units
            )
            (got,) = decoder.predict({"feat": probe}).values()
            psnr = 10 * np.log10(1.0 / max(float(np.mean((got - expected) ** 2)), 1e-12))
            if psnr >= MIN_PSNR:
                break
            rejected.append(f"{units.name}: {psnr:.1f}dB")
        else:
            raise RuntimeError("the decoder is wrong on every compute unit: " + "; ".join(rejected))
        self._decoder = decoder
        self.units = units.name

    def render(self, volumes: list[np.ndarray], kp_s: np.ndarray, kp_d: np.ndarray) -> np.ndarray:
        warped = self._warp.predict(
            [
                {"f_s": volume[None], "kp_s": kp_s[i : i + 1], "kp_d": kp_d[i : i + 1]}
                for i, volume in enumerate(volumes)
            ]
        )
        decoded = self._decoder.predict([{"feat": next(iter(w.values()))} for w in warped])
        images = np.concatenate([next(iter(d.values())) for d in decoded], 0)
        return (np.clip(images, 0, 1) * 255).astype(np.uint8).transpose(0, 2, 3, 1)


def main() -> int:
    connection = Client(
        sys.argv[1], family="AF_UNIX", authkey=bytes.fromhex(sys.stdin.readline().strip())
    )
    models = _Models(Path(connection.recv()))
    connection.send(models.units)
    clips: dict[str, np.ndarray] = {}
    while True:
        try:
            message = connection.recv()
        except EOFError:
            return 0  # the daemon closed its end, or is gone
        if message[0] == "clip":
            _, name, path = message
            # Into memory, not mapped. Mapped, the pages are file cache - the first
            # thing the system gives up when memory is tight - and a render that has to
            # read its 4.2MB volume back off the disk takes 50-190ms a frame instead of
            # 34. Measured on a 36GB machine under other work: a run of batches like
            # that every few seconds, every one a frozen mouth. ~550MB a clip.
            clips[name] = np.load(path)
            connection.send(True)
            continue
        _, frames, kp_s, kp_d = message
        volumes = [clips[name][index].astype(np.float32) for name, index in frames]
        connection.send_bytes(np.ascontiguousarray(models.render(volumes, kp_s, kp_d)).tobytes())


INTERPRETER = (sys.executable, "-P")
"""How the child is started. `-P` keeps the working directory off its import path.

Without it `-m` puts the working directory first, and the resident's is the owner's
checkout - which holds a `daemon/` of its own. v0.1.90 shipped that way: the child
imported the checkout's older package, found no `face_talkinghead` in it, and the
engine never started on the one machine it was built for."""


class RenderWorker:
    """The daemon's side: start the worker, hand it clips, ask it for crops.

    Blocking, and meant to be called from one worker thread - a request and its answer
    are a pair on one connection.
    """

    def __init__(self, models: Path) -> None:
        self._directory = tempfile.TemporaryDirectory(prefix="daemon-face-")
        address = str(Path(self._directory.name) / "render.sock")
        key = os.urandom(32)
        # A plain socket rather than `multiprocessing.connection.Listener`, for the one
        # thing that class cannot do: give up. A worker that dies before it connects
        # would leave `accept` - and so the daemon's startup - waiting for ever.
        server = socket.socket(socket.AF_UNIX)
        server.bind(address)
        server.listen(1)
        server.settimeout(START_TIMEOUT)
        self._process = subprocess.Popen(
            [*INTERPRETER, "-m", "daemon.face_talkinghead.worker", address],
            stdin=subprocess.PIPE,
        )
        assert self._process.stdin is not None
        self._process.stdin.write(key.hex().encode() + b"\n")
        self._process.stdin.close()
        try:
            accepted, _ = server.accept()
            accepted.setblocking(True)
            self._connection = Connection(accepted.detach())
            deliver_challenge(self._connection, key)
            answer_challenge(self._connection, key)
            self._connection.send(str(models))
            self.units: str = self._connection.recv()
            """Which compute unit the decoder passed its reference check on."""
        except BaseException:
            self._process.kill()
            self._directory.cleanup()
            raise
        finally:
            server.close()

    def add(self, name: str, volumes: Path) -> None:
        self._connection.send(("clip", name, str(volumes)))
        self._connection.recv()

    def render(
        self, frames: list[tuple[str, int]], kp_s: np.ndarray, kp_d: np.ndarray
    ) -> np.ndarray:
        """One 512px RGB crop per `(clip, frame)`, uint8 `(batch, 512, 512, 3)`."""
        self._connection.send(("render", frames, kp_s, kp_d))
        return np.frombuffer(self._connection.recv_bytes(), np.uint8).reshape(
            len(frames), CROP, CROP, 3
        )

    def close(self) -> None:
        self._connection.close()
        try:
            self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._process.kill()
        self._directory.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
