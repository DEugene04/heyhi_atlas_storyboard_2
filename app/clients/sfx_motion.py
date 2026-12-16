"""
app/clients/sfx_motion.py

Finds WHEN things move in a rendered clip, by measuring, so that no model has to guess a time from a few small frames.

The clip is read at a low resolution and two frames after each other are compared: the share of the picture that
changed says how much moves. A run of frames that changed is one movement; it has a start (the first frame in which
the change shows), a length, a strength (the most of the picture that changed in one step) and the area it covers.
The vision model is later shown each movement up close (before, during, after, cropped to the area that changed) and
only says what it is and what it would sound like: the times are the measured ones.

This finds every movement: a presenter's hands, a camera drift and a slide element appearing all change pixels. What
each one IS is the vision model's job; a movement it says makes no sound is dropped there.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

from app.utils.ffmpeg_utils import run_ffmpeg

FPS = 12                    # frames a second compared: 83 ms between them is finer than a viewer hears a lag
WIDTH, HEIGHT = 160, 90     # small, so a compression flicker is smoothed away and a whole clip is a few MB
PIXEL_STEP = 14             # grey levels (of 255) a pixel must change by between two frames to count as changed
START = 0.004               # share of the picture changed in one step that starts a movement (a lip flap is ~0.001)
KEEP = 0.002                # a movement goes on while at least this much changes
MERGE_GAP = 0.25            # seconds of stillness inside one movement: a fade with a pause is still one movement
MAX_EVENTS = 6              # the strongest movements of a clip; more is noise, and each costs the vision model a look
MIN_BOX = 0.3               # the smallest crop (share of the picture's width and height): enough to see what it is
BOX_PAD = 0.1
CROP_WIDTH = 512            # a crop is shown at this width
OVERVIEW_WIDTH = 384
READ_TIMEOUT_S = 120


class MotionError(RuntimeError):
    pass


def read_frames(clip: Path, seconds: float) -> np.ndarray:
    """(n, HEIGHT, WIDTH) grey frames of the first `seconds` of the clip at FPS."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise MotionError("'ffmpeg' not found on PATH")
    done = subprocess.run([ffmpeg, "-v", "error", "-i", str(clip), "-t", f"{seconds:g}", "-vf",
                           f"fps={FPS},scale={WIDTH}:{HEIGHT},format=gray", "-f", "rawvideo", "-"],
                          capture_output=True, timeout=READ_TIMEOUT_S)
    if done.returncode:
        raise MotionError(f"ffmpeg could not read {clip}: {done.stderr.decode(errors='replace').strip()[-300:]}")
    size = WIDTH * HEIGHT
    count = len(done.stdout) // size
    return np.frombuffer(done.stdout, dtype=np.uint8)[: count * size].reshape(count, HEIGHT, WIDTH)


def _box(changed: np.ndarray) -> list[float]:
    """[x0, y0, x1, y1] as shares of the picture around where the pixels changed: the middle 96 % of them, padded, and
    never smaller than MIN_BOX, so a crop shows what moved with enough around it to recognise it."""
    ys, xs = np.nonzero(changed)
    if not len(xs):
        return [0.0, 0.0, 1.0, 1.0]
    (x0, x1), (y0, y1) = np.percentile(xs, [2, 98]), np.percentile(ys, [2, 98])
    x0, x1, y0, y1 = x0 / WIDTH, (x1 + 1) / WIDTH, y0 / HEIGHT, (y1 + 1) / HEIGHT
    out = []
    for lo, hi in ((x0, x1), (y0, y1)):
        lo, hi = lo - BOX_PAD, hi + BOX_PAD
        if hi - lo < MIN_BOX:
            middle = (lo + hi) / 2
            lo, hi = middle - MIN_BOX / 2, middle + MIN_BOX / 2
        lo, hi = max(lo, 0.0), min(hi, 1.0)
        out.append((lo, hi))
    return [round(float(v), 3) for v in (out[0][0], out[1][0], out[0][1], out[1][1])]


def events_from_frames(frames: np.ndarray, fps: float = FPS) -> list[dict]:
    """The movements in a stack of grey frames: [{start, end, strength, box}] in time order, at most MAX_EVENTS (the
    strongest). `start` is the time of the first frame in which the change shows."""
    if len(frames) < 2:
        return []
    steps = np.abs(frames[1:].astype(np.int16) - frames[:-1].astype(np.int16)) > PIXEL_STEP
    energy = steps.mean(axis=(1, 2))
    active = energy >= KEEP
    runs, i = [], 0
    while i < len(active):
        if not active[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(active) and active[j + 1]:
            j += 1
        if runs and i - runs[-1][1] - 1 <= MERGE_GAP * fps:
            runs[-1][1] = j
        else:
            runs.append([i, j])
        i = j + 1
    events = []
    for first, last in runs:
        if energy[first:last + 1].max() < START:
            continue
        events.append({"start": round((first + 1) / fps, 2), "end": round((last + 2) / fps, 2),
                       "strength": round(float(energy[first:last + 1].max()), 4),
                       "box": _box(steps[first:last + 1].any(axis=0))})
    strongest = sorted(events, key=lambda e: -e["strength"])[:MAX_EVENTS]
    return sorted(strongest, key=lambda e: e["start"])


def find_events(clip: Path, seconds: float) -> list[dict]:
    return events_from_frames(read_frames(clip, seconds))


def _still(clip: Path, at: float, target: Path, width: int, box: list[float] | None = None) -> tuple[float, Path]:
    crop = (f"crop=iw*{box[2] - box[0]:.3f}:ih*{box[3] - box[1]:.3f}:iw*{box[0]:.3f}:ih*{box[1]:.3f},") if box else ""
    run_ffmpeg(["-ss", f"{max(at, 0):.2f}", "-i", clip, "-frames:v", "1", "-vf", f"{crop}scale={width}:-2", target],
               expect=target, label="sfx still")
    return at, target


def overview_frames(clip: Path, seconds: float, folder: Path) -> list[tuple[float, Path]]:
    """Three whole frames (near the start, the middle and near the end): what the place is, for the ambience."""
    times = [0.1, seconds / 2, max(seconds - 0.15, 0.1)]
    return [_still(clip, at, folder / f"overview{n}.png", OVERVIEW_WIDTH) for n, at in enumerate(times)]


def event_frames(clip: Path, event: dict, seconds: float, folder: Path, index: int) -> list[tuple[str, Path]]:
    """(label, png) for one movement: the changed area just before it, in the middle of it and after it, and the whole
    picture in the middle of it, so the model sees what moved and where it sits."""
    start, end = event["start"], event["end"]
    middle = min(start + (end - start) / 2, start + 1.0)
    shots = [("before it starts", max(start - 0.25, 0.0), event["box"], CROP_WIDTH),
             ("in the middle of it", middle, event["box"], CROP_WIDTH),
             ("after it", min(end + 0.15, seconds - 0.05), event["box"], CROP_WIDTH),
             ("the whole picture in the middle of it", middle, None, OVERVIEW_WIDTH)]
    return [(label, _still(clip, at, folder / f"event{index}_{n}.png", width, box)[1])
            for n, (label, at, box, width) in enumerate(shots)]


if __name__ == "__main__":
    # python -m app.clients.sfx_motion clip.webm [clip2.webm ...]: the measured movements of each clip, free (no model).
    import sys

    from app.utils.ffmpeg_utils import get_duration
    for name in sys.argv[1:]:
        length = get_duration(Path(name))
        found = find_events(Path(name), length)
        print(f"{Path(name).name} ({length:.1f} s): " + ("no movement" if not found else ""))
        for number, e in enumerate(found, start=1):
            print(f"  {number}. starts {e['start']:.2f} s, lasts {e['end'] - e['start']:.2f} s, "
                  f"changes up to {e['strength'] * 100:.1f} % of the picture, area {e['box']}")
