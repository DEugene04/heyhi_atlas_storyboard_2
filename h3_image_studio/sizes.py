"""Canvas sizes for MiniMax-H3-Image: aspect ratio x megapixels, or picture 1 scaled to megapixels.

The model works on a grid of 32 px. The maths follows SatoDive's engine.py (itself ComfyUI's ResolutionSelector:
megapixels x 1024 x 1024, each side rounded to 32), so 16 MP at 1:1 is 4096x4096.
"""
from __future__ import annotations

import math

MULTIPLE = 32
MAX_SIDE = 16384                      # ComfyUI's MAX_RESOLUTION
MEGAPIXELS = [1, 4, 8, 16, 24]
RATIOS = {"1:1": (1, 1), "4:5": (4, 5), "5:4": (5, 4), "3:4": (3, 4), "4:3": (4, 3), "2:3": (2, 3), "3:2": (3, 2),
          "9:16": (9, 16), "16:9": (16, 9), "21:9": (21, 9)}


def snap(value: float) -> int:
    return max(MULTIPLE, int(round(value / MULTIPLE)) * MULTIPLE)


def _limit_side(w: int, h: int) -> tuple[int, int]:
    if max(w, h) <= MAX_SIDE:
        return w, h
    s = MAX_SIDE / max(w, h)
    return max(MULTIPLE, int(w * s) // MULTIPLE * MULTIPLE), max(MULTIPLE, int(h * s) // MULTIPLE * MULTIPLE)


def ratio_size(ratio: str, megapixels: float) -> tuple[int, int]:
    """Width x height of `ratio` ("16:9") at about `megapixels`."""
    rw, rh = RATIOS[ratio]
    scale = math.sqrt(megapixels * 1024 * 1024 / (rw * rh))
    return _limit_side(snap(rw * scale), snap(rh * scale))


def fit_size(w: int, h: int, megapixels: float) -> tuple[int, int]:
    """Grid size for a w x h picture at about `megapixels` that keeps its aspect as exactly as the grid allows.

    Searched within +-12 % of the area first; the window widens (25 %, 40 %) only when the shape would be off by
    more than 0.5 % (small sizes have a coarse grid). The whole picture is kept: it is resized, never cropped.
    """
    target, aspect = megapixels * 1024 * 1024, w / h
    best = None
    for window in (0.12, 0.25, 0.40):
        for cw in range(MULTIPLE, MAX_SIDE + 1, MULTIPLE):
            ch = snap(cw / aspect)
            if ch > MAX_SIDE:
                continue
            dev = cw * ch / target - 1
            if abs(dev) > window:
                continue
            key = (round(abs((cw / ch) / aspect - 1), 4), abs(dev))
            if best is None or key < best[0]:
                best = (key, cw, ch)
        if best is not None and best[0][0] <= 0.005:
            break
    if best is None:                  # extreme targets: plain snap
        s = math.sqrt(target / (w * h))
        return _limit_side(snap(w * s), snap(h * s))
    return best[1], best[2]
