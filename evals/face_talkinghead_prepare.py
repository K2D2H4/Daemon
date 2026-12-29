"""Turn one clip into the cache the talking-head lip-sync engine reads at runtime.

By hand, once per clip. **Never in CI** and never from the daemon - same separation as
`evals/face_lipsync_prepare.py`, and for the same reason: face detection and the two
extractor networks run here so the runtime needs neither.

    <prep-python> -m evals.face_talkinghead_prepare ~/Daemon/data/face/idle1.mp4 \
        --out ~/Daemon/data/face/talkinghead/idle1 --ref ref.wav

## What the operator must have

A separate interpreter with Ampixa's `talkinghead` installed from source
(https://github.com/Ampixa/talkinghead, Apache-2.0; developed against commit
7200e67e3522fb4875bd64d3024d58872ad36445). It fetches its own weights on first use.
None of it is a daemon dependency: the runtime uses the handful of files this tool
copies into `<out>/../models`.

`--ref` is a short 16 kHz mono recording of any sentence. Its first motion frame is the
**rest expression** every mouth is measured against, and it has to come from speech
rather than from silence: with a reference taken out of a silent lead-in the mouth
stayed shut for the whole utterance (inner-lip gap 2.52 -> 0.08 px, measured on the
prototype). `say -v Yuna -o ref.aiff "..."` and an ffmpeg resample is enough.

## What it writes

  * `frames.npy` - the clip, uint8 BGR `(n, h, w, 3)`, for `np.load(mmap_mode="r")`.
    What a spoken frame is pasted into.
  * `volumes.npy` - the appearance volume per frame, fp16 `(n, 32, 16, 64, 64)`. The
    renderer warps this; it is why the clip keeps its own hair, hands and head
    motion.
  * `source.npz` - per-frame source keypoints (`pitch yaw roll t exp scale kp`), the
    crop-to-frame affine `M`, and `rest_*`, the rest expression. Not the clip's eye
    state: the motion model is conditioned on upstream's template eyes, and the
    eyes on screen are the clip's own because only `exp` is taken from the motion.
  * `idle.bin` + `idle_offsets` in `source.npz` - every frame rendered through the
    model with the mouth at rest, as JPEGs back to back. What the face shows when it
    is not speaking, so that speaking changes the mouth and not the picture quality.
  * `meta.json` - fps, size, frame count, crop scale.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

CROP_SCALE = 1.7
"""Tighter than upstream's 2.3. The crop is 512px whatever it covers, so a tighter one
is pasted back at 1.05x instead of 1.43x - the owner picked this sharpness by eye, and
it costs nothing per frame."""

JPEG_QUALITY = 85
"""`daemon/face_lipsync/render.py:JPEG_QUALITY`. Idle and spoken frames must leave the
same encoder at the same setting or the picture shifts when speech starts."""

RUNTIME_MODELS = (
    "common/defaults.json",
    "common/defaults.npz",
    "web/hubert_body.onnx",
    "web/hubert_out.onnx",
    "web/lmdm.onnx",
    "web/stitch.onnx",
    "coreml/warp.mlpackage",
    "coreml/decoder.mlpackage",
    "coreml/decoder_ref.npz",
)
"""Everything the runtime opens, and nothing the setup-only networks need."""

BATCH = 4


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("clip", type=Path, help="the clip's mp4")
    parser.add_argument("--out", type=Path, required=True, help="cache directory to write")
    parser.add_argument(
        "--ref", type=Path, required=True, help="16 kHz mono speech, for the rest expression"
    )
    args = parser.parse_args()

    import librosa
    from ampixa_talkinghead import avatar as av
    from ampixa_talkinghead import renderers, weights
    from ampixa_talkinghead._compositor import PutBack
    from ampixa_talkinghead.onnx_runtime import OneStepMotion

    upstream_defaults = av.load_defaults

    def defaults() -> dict:
        kw = upstream_defaults()
        kw["crop_scale"] = CROP_SCALE
        return kw

    av.load_defaults = defaults  # the only knob Avatar takes its crop from
    probe = cv2.VideoCapture(str(args.clip))
    fps = probe.get(cv2.CAP_PROP_FPS)
    probe.release()
    if not fps or fps <= 0:
        print(f"cannot read a frame rate from {args.clip}", file=sys.stderr)
        return 1

    avatar = av.Avatar(str(args.clip), renderer="realtime")
    info, kw = avatar.info, avatar.kw
    if info["is_image_flag"]:
        print(f"{args.clip} is a still image; this cache is for clips", file=sys.stderr)
        return 1
    n = len(info["x_s_info_lst"])
    height, width = info["img_rgb_lst"][0].shape[:2]

    # The rest expression: the first motion frame of a spoken sentence (module docstring).
    rng = np.random.default_rng(1)
    avatar._noise = lambda: rng.standard_normal((1, 80, 265), dtype=np.float32)
    avatar._motion = OneStepMotion(avatar._onnx_networks(), lambda: avatar._noise())
    ref, _ = librosa.load(str(args.ref), sr=av.SR)
    ref_frames = int(np.ceil(len(ref) / av.SR * av.FPS))
    rest = avatar._motion_seq(
        avatar._audio_features(ref, ref_frames), av._emotion(None, kw["emo"])
    )[0]

    args.out.mkdir(parents=True, exist_ok=True)
    frames = np.lib.format.open_memmap(
        args.out / "frames.npy", mode="w+", dtype=np.uint8, shape=(n, height, width, 3)
    )
    volumes = np.lib.format.open_memmap(
        args.out / "volumes.npy",
        mode="w+",
        dtype=np.float16,
        shape=(n, *info["f_s_lst"][0].shape[1:]),
    )
    for k in range(n):
        frames[k] = cv2.cvtColor(info["img_rgb_lst"][k], cv2.COLOR_RGB2BGR)
        volumes[k] = info["f_s_lst"][k][0]
    frames.flush()
    volumes.flush()

    # Every frame through the model with the mouth at rest: the idle picture.
    stitch = avatar._speech_stitch(n, 0.0)
    stitch.d0 = rest
    render, _ = renderers.create("realtime")
    paste = PutBack()
    offsets = [0]
    with (args.out / "idle.bin").open("wb") as idle:
        for first in range(0, n, BATCH):
            ids = range(first, min(first + BATCH, n))
            kp = [stitch(info["x_s_info_lst"][k], rest) for k in ids]
            images = render(
                [info["f_s_lst"][k].astype(np.float32) for k in ids],
                np.concatenate([pair[0] for pair in kp]).astype(np.float32),
                np.concatenate([pair[1] for pair in kp]).astype(np.float32),
            )
            for k, image in zip(ids, images, strict=True):
                frame = paste(info["img_rgb_lst"][k], paste.to_hwc(image), info["M_c2o_lst"][k])
                ok, jpeg = cv2.imencode(
                    ".jpg",
                    cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
                )
                if not ok:
                    print(f"frame {k} did not encode", file=sys.stderr)
                    return 1
                idle.write(jpeg.tobytes())
                offsets.append(offsets[-1] + len(jpeg))

    source = {
        key: np.concatenate([frame[key] for frame in info["x_s_info_lst"]], 0)
        for key in info["x_s_info_lst"][0]
    }
    np.savez(
        args.out / "source.npz",
        **source,
        M=np.stack(info["M_c2o_lst"]).astype(np.float32),
        idle_offsets=np.asarray(offsets, np.int64),
        **{f"rest_{key}": np.asarray(value, np.float32) for key, value in rest.items()},
    )
    (args.out / "meta.json").write_text(
        json.dumps(
            {"fps": fps, "size": [width, height], "frames": n, "crop_scale": CROP_SCALE}, indent=2
        )
        + "\n"
    )

    models = args.out.parent / "models"
    for rel in RUNTIME_MODELS:
        target = models / rel
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        found = weights.path(rel)
        if found.is_dir():
            shutil.copytree(found, target)
        else:
            shutil.copy2(found, target)
    print(f"{args.out}: {n} frames, {width}x{height}, {fps:.3f} fps; models under {models}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
