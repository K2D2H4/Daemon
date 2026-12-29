"""A rendered 512px face crop back into its clip frame.

Upstream's `_compositor.PutBack` does this with a sampling map cached per affine, which
suits one photo and one affine. A clip has an affine per frame, and a map per frame is
2.9MB each - 380MB for one 131-frame clip. `cv2.warpAffine` restricted to the face's
bounding box is the same sampling with nothing held.
"""

from __future__ import annotations

import cv2
import numpy as np

from daemon.face_talkinghead.vendor.get_mask import get_mask

CROP = 512

_MASK = np.ascontiguousarray(get_mask(CROP, CROP, 0.9, 0.9)[:, :, 0])
"""Upstream's feathered square: 1 inside, falling to 0 over the outer 5% each side."""

_CORNERS = np.array([[0, 0, 1], [CROP, 0, 1], [0, CROP, 1], [CROP, CROP, 1]], dtype=np.float64)


def paste(frame: np.ndarray, crop: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """`frame` with `crop` blended in where `affine` puts it. Both uint8, same channel
    order; `affine` is 2x3, crop pixels to frame pixels. `frame` is not written to."""
    height, width = frame.shape[:2]
    corners = _CORNERS @ affine.T
    x0, y0 = np.floor(corners.min(0)).astype(int)
    x1, y1 = np.ceil(corners.max(0)).astype(int) + 1
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, width), min(y1, height)
    out = np.array(frame)
    if x1 <= x0 or y1 <= y0:
        return out
    local = affine.copy()
    local[:, 2] -= (x0, y0)
    size = (int(x1 - x0), int(y1 - y0))
    warped = cv2.warpAffine(crop, local, size, flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(_MASK, local, size, flags=cv2.INTER_LINEAR)[..., None]
    region = out[y0:y1, x0:x1]
    blended = mask * warped + (1.0 - mask) * region
    region[:] = np.clip(blended, 0, 255).astype(np.uint8)
    return out
