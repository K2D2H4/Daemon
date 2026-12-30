"""Drive the assembled daemon's talking-head face and measure what comes off the socket.

By hand, on a Mac that has the prepared clips. **Never in CI** - it starts the Core ML
render worker and reads the clip caches.

    python3 -m evals.face_talkinghead_live --data-dir /path/to/data \
        --wav answer_24k.wav --arrivals answer.json --out /tmp/face_talkinghead_live

`evals/face_lipsync_live.py` for the second engine, and the same seam: everything from
`SpeechClock.fed` down is the product - `create_app` and its lifespan,
`_build_talkinghead`, the ONNX motion networks, the render worker process,
`_talkinghead_loop`, uvicorn and `/face/frames` over a real connection. Gemini Live and
the speaker are not; the audio comes from a wav.

What replaces them is not a constant rate. `--arrivals` is a recording of when a real
answer's audio actually reached the client - `[[seconds after the first chunk, seconds
of audio held by then], ...]` - and the wav is handed over on that schedule, because
the thing this engine is sensitive to is exactly how little audio there is at the start
of a turn. The first chunk is stamped `TALKINGHEAD_PLAYBACK_DELAY` late, the way
`daemon/voice/conversation.py` stamps it.

Three phases: an answer start to finish, the same answer cut off a third of the way in
(a barge-in rebuilds the clock and the face leaves `speaking`), and an idle stretch.
For each, what the socket delivered - frames a second and the gaps between them - and
the engine's own line about how far the mouth trailed. Then an mp4 with the sound laid
where it would have been heard, because the pass mark is a person looking at it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import subprocess
import wave
from pathlib import Path

import cv2
import httpx
import numpy as np
import uvicorn

PUMP_HZ = 25.0
"""`daemon/voice/conversation.py:_face_pump`'s own rate, so `speaking` rises and falls
here exactly as it does in a real conversation."""


def read_wav(path: Path) -> tuple[bytes, int]:
    """16-bit mono PCM and its rate. Refuses anything else rather than resampling:
    the ring is built at the voice path's 24kHz and `resample_to_whisper` will not
    take another rate."""
    with wave.open(str(path), "rb") as handle:
        if handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise SystemExit(
                f"{path}: need 16-bit mono, got {handle.getnchannels()}ch "
                f"{handle.getsampwidth() * 8}-bit"
            )
        return handle.readframes(handle.getnframes()), handle.getframerate()


class FrameReader:
    """Everything `/face/frames` sent, with the time each one arrived.

    The arrival time is the measurement. A generator that produced 24 frames a second
    into a socket nobody drained would look identical from the renderer's side, which
    is why this is read over a real connection rather than out of the `Slot`.
    """

    def __init__(self) -> None:
        self.frames: list[bytes] = []
        self.arrivals: list[float] = []
        self.keepalives = 0
        self.closed_at: float | None = None
        self.status: int | None = None

    async def run(self, base_url: str) -> None:
        loop = asyncio.get_running_loop()
        timeout = httpx.Timeout(None)
        async with httpx.AsyncClient(base_url=base_url, timeout=timeout) as client:
            async with client.stream("GET", "/face/frames") as response:
                self.status = response.status_code
                if response.status_code != 200:
                    self.closed_at = loop.time()
                    return
                # multipart/x-mixed-replace, parsed by the declared Content-Length
                # rather than by scanning for the next boundary: a JPEG is binary and
                # may contain the boundary bytes, and a scanner would truncate exactly
                # the frames this is meant to measure.
                buf = b""
                async for chunk in response.aiter_bytes():
                    buf += chunk
                    while True:
                        head_end = buf.find(b"\r\n\r\n")
                        if head_end < 0:
                            break
                        head = buf[:head_end]
                        length = None
                        for hline in head.split(b"\r\n"):
                            if hline.lower().startswith(b"content-length"):
                                length = int(hline.split(b":")[1])
                        if length is None:
                            if b"--\r\n" in head or head.endswith(b"--"):
                                buf = b""
                            break
                        body_at = head_end + 4
                        if len(buf) < body_at + length:
                            break
                        self.frames.append(buf[body_at : body_at + length])
                        self.arrivals.append(loop.time())
                        buf = buf[body_at + length :]
        self.closed_at = loop.time()


async def answer(
    clock,
    face,
    pcm: bytes,
    arrivals: list[list[float]],
    *,
    rate: int,
    delay: float,
    stop: float | None,
):
    """Hand `pcm` over on the recorded schedule. Returns when it starts being heard.

    `stop`, in seconds of schedule, ends the hand-over early: nothing more arrives, and
    the caller then does what a barge-in does.
    """
    loop = asyncio.get_running_loop()
    began = loop.time()
    sent = 0
    for after, held in arrivals:
        if stop is not None and after > stop:
            break
        await asyncio.sleep(max(0.0, began + after - loop.time()))
        upto = min(int(held * rate) * 2, len(pcm))
        now = loop.time()
        # Only the chunk that finds the speaker empty is pushed back; the rest queue
        # behind it by `SpeechClock`'s own arithmetic.
        clock.fed(pcm[sent:upto], now + delay if sent == 0 else now)
        clock.pump(now, generating=True)
        sent = upto
    return began + delay


def report(name: str, reader: FrameReader, mark: int, began: float, until: float) -> None:
    arrivals = np.array([at for at in reader.arrivals[mark:] if began <= at <= until])
    gaps = np.diff(arrivals) * 1000.0
    print(
        f"{name}: {len(arrivals)} frames in {until - began:.1f}s = "
        f"{len(arrivals) / (until - began):.2f}fps; gap median {np.median(gaps):.1f}ms "
        f"p95 {np.percentile(gaps, 95):.1f}ms max {gaps.max():.1f}ms; "
        f"gaps over 60ms: {int((gaps > 60).sum())}"
    )


def write_video(
    path: Path, reader: FrameReader, began: float, until: float, wav: Path, heard_at: float
) -> None:
    """What the page showed from `began` to `until`, at 25fps, with the answer's sound
    starting where it was heard."""
    frames = [
        (at, jpeg) for at, jpeg in zip(reader.arrivals, reader.frames, strict=True) if at <= until
    ]
    first = cv2.imdecode(np.frombuffer(frames[0][1], np.uint8), cv2.IMREAD_COLOR)
    silent = path.with_suffix(".silent.mp4")
    writer = cv2.VideoWriter(
        str(silent), cv2.VideoWriter_fourcc(*"mp4v"), 25, (first.shape[1], first.shape[0])
    )
    cursor = 0
    for tick in range(int((until - began) * 25)):
        at = began + tick / 25
        while cursor + 1 < len(frames) and frames[cursor + 1][0] <= at:
            cursor += 1
        writer.write(cv2.imdecode(np.frombuffer(frames[cursor][1], np.uint8), cv2.IMREAD_COLOR))
    writer.release()
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(silent),
            "-itsoffset",
            f"{heard_at - began:.3f}",
            "-i",
            str(wav),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
    )
    silent.unlink()


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--wav", type=Path, required=True, help="16-bit mono 24kHz")
    parser.add_argument(
        "--arrivals", type=Path, required=True, help="[[seconds, seconds of audio held], ...]"
    )
    parser.add_argument("--port", type=int, default=8792)
    parser.add_argument("--out", type=Path, default=Path("/tmp/face_talkinghead_live"))
    parser.add_argument("--settle", type=float, default=15.0, help="seconds idle before phase 1")
    args = parser.parse_args()

    from daemon.app import TALKINGHEAD_PLAYBACK_DELAY, create_app
    from daemon.config import Settings
    from daemon.face import SpeechClock

    logging.basicConfig(level=logging.INFO, format="  [daemon] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args.out.mkdir(parents=True, exist_ok=True)
    pcm, rate = read_wav(args.wav)
    arrivals = json.loads(args.arrivals.read_text())
    seconds = len(pcm) / (rate * 2)

    settings = Settings(
        _env_file=None,
        provider="ollama",
        data_dir=args.data_dir,
        face_lipsync_enabled=True,
        voice_enabled=False,
        wake_enabled=False,
        proactive_enabled=False,
        port=args.port,
    )
    app = create_app(settings)
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=args.port, log_level="warning")
    )
    serving = asyncio.create_task(server.serve())
    for _ in range(1200):
        await asyncio.sleep(0.1)
        if server.started:
            break
    else:
        raise SystemExit("uvicorn never started")
    base = f"http://127.0.0.1:{args.port}"
    async with httpx.AsyncClient(base_url=base, timeout=10.0) as client:
        manifest = (await client.get("/face/manifest")).json()
    print(f"/face/manifest lipsync = {json.dumps(manifest['lipsync'])}")
    if manifest["lipsync"] is False:
        raise SystemExit(
            "the talking-head engine did not assemble - could not check, which is not a pass"
        )

    loop = asyncio.get_running_loop()
    face = app.state.face
    reader = FrameReader()
    reading = asyncio.create_task(reader.run(base))

    async def pump(clock) -> None:
        while True:
            await asyncio.sleep(1.0 / PUMP_HZ)
            clock.pump(loop.time(), resting="listening")

    # Long enough for the loop to have read every clip through once (`warm`): an answer
    # in the first seconds after start is a different measurement from every later one.
    await asyncio.sleep(args.settle)
    report("idle before", reader, 0, loop.time() - 2.5, loop.time())

    print("\nphase 1 - one answer, start to finish")
    clock = SpeechClock(face, sample_rate=rate, bytes_per_frame=2, pcm_sink=app.state.face_pcm_sink)
    pumping = asyncio.create_task(pump(clock))
    mark, began = len(reader.frames), loop.time()
    heard = await answer(
        clock, face, pcm, arrivals, rate=rate, delay=TALKINGHEAD_PLAYBACK_DELAY, stop=None
    )
    await asyncio.sleep(max(0.0, heard + seconds + 2.0 - loop.time()))
    report("answer", reader, mark, heard, heard + seconds)
    report("the second after it", reader, mark, heard + seconds, heard + seconds + 1.0)
    write_video(
        args.out / "answer.mp4", reader, began - 1.0, heard + seconds + 1.5, args.wav, heard
    )

    print("\nphase 2 - the same answer, cut off")
    mark, began = len(reader.frames), loop.time()
    cut = seconds / 3
    heard = await answer(
        clock, face, pcm, arrivals, rate=rate, delay=TALKINGHEAD_PLAYBACK_DELAY, stop=cut
    )
    await asyncio.sleep(max(0.0, began + cut - loop.time()))
    pumping.cancel()
    clock = SpeechClock(face, sample_rate=rate, bytes_per_frame=2, pcm_sink=app.state.face_pcm_sink)
    clock.pump(loop.time(), resting="listening")
    pumping = asyncio.create_task(pump(clock))
    cut_at = loop.time()
    await asyncio.sleep(3.0)
    report("after the cut", reader, mark, cut_at, cut_at + 3.0)
    write_video(args.out / "cut.mp4", reader, began - 0.5, cut_at + 2.5, args.wav, heard)

    print("\nphase 3 - and an answer straight after it")
    mark, began = len(reader.frames), loop.time()
    heard = await answer(
        clock, face, pcm, arrivals, rate=rate, delay=TALKINGHEAD_PLAYBACK_DELAY, stop=None
    )
    await asyncio.sleep(max(0.0, heard + seconds + 2.0 - loop.time()))
    report("answer", reader, mark, heard, heard + seconds)

    pumping.cancel()
    reading.cancel()
    server.should_exit = True
    await serving
    print(f"\nwrote {args.out}/answer.mp4 and cut.mp4")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
