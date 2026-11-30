"""Build the MiniMax H3 presenter demo from short audio-referenced clips.

The video model sees a green display, never the source slide text. The exact
PDF pages are composited into that display after generation, then the original
ElevenLabs v4 narration and timed subtitles are added in post.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from app.utils.chroma_composite import (
    _despill_green,
    _soft_green_mask,
    detect_green_rect,
)
from bench.assemble_full_h3_demos import H3, MAX_SPEECH_SECONDS, START_GAP, duration


WORK = H3 / "case3_presenter"
SHOT_COUNT = 12
SHOT_SECONDS = 5.125
SHOT_GAP = 5.0
TOTAL_SECONDS = 60.0
SOURCE_PDF = Path(r"C:\Users\Daffa\Downloads\7) Innovation Management.pdf")


def detect_chroma_display(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    """Locate the saturated green screen without merging it with studio plants."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (45, 150, 150), (75, 255, 255))
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < frame.shape[0] * frame.shape[1] * 0.04:
        return None
    return cv2.boundingRect(contour)


def run(*args: str) -> None:
    subprocess.run(args, check=True)


def prepare() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    voices = [H3 / "elevenlabs_v4" / f"case3_scene{i}.mp3" for i in range(1, 6)]
    for voice in voices:
        if not voice.exists():
            raise FileNotFoundError(voice)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for voice in voices:
        cmd += ["-i", str(voice)]
    filters = []
    for i, voice in enumerate(voices):
        tempo = max(1.0, duration(voice) / MAX_SPEECH_SECONDS)
        delay_ms = round(i * START_GAP * 1000)
        filters.append(
            f"[{i}:a]aresample=48000,atempo={tempo:.6f},"
            f"asetpts=PTS-STARTPTS,adelay={delay_ms}|{delay_ms}[a{i}]"
        )
    filters.append(
        "".join(f"[a{i}]" for i in range(5))
        + f"amix=inputs=5:duration=longest:normalize=0,apad,atrim=0:{TOTAL_SECONDS}[aout]"
    )
    full_voice = WORK / "case3_full_voice.wav"
    run(*(cmd + ["-filter_complex", ";".join(filters), "-map", "[aout]",
                 "-c:a", "pcm_s16le", str(full_voice)]))

    refs = WORK / "voice_refs"
    refs.mkdir(exist_ok=True)
    for i in range(SHOT_COUNT):
        run("ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{i * SHOT_GAP:.3f}", "-i", str(full_voice),
            "-t", f"{SHOT_SECONDS:.3f}", "-af", f"apad=whole_dur={SHOT_SECONDS}",
            "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
            str(refs / f"shot{i+1:02}.wav"))
        gesture = (
            "She gives one small open-hand gesture toward the display."
            if i % 3 == 0 else
            "She glances briefly at the display, then back at the camera."
            if i % 3 == 1 else
            "She speaks calmly with her hands relaxed in front of her."
        )
        prompt = (
            "subject_definitions:\n"
            "<Picture 1> shows the professional female presenter on the left and "
            "a flat green display placeholder on the right.\n"
            "<Audio 1> is the English narration voice reference.\n\n"
            "summary:\n"
            "One continuous locked-off studio shot. The presenter speaks to camera "
            "with natural lip movement in sync with <Audio 1>. " + gesture + " "
            "Keep her identity, navy suit, gray studio, and left-side placement "
            "consistent with <Picture 1>. The bright green rectangle stays one "
            "flat even green with straight crisp edges, entirely on the right, "
            "unobstructed and unchanged for the whole clip. The camera stays "
            "static. No cuts, extra people, objects, titles, subtitles, other "
            "writing or logos.\n"
        )
        (WORK / f"shot{i+1:02}_prompt.txt").write_text(prompt, encoding="utf-8")
    manifest = {
        "model": "MiniMax-H3 Ref2VA GGUF Q4_K with matching 4-step Turbo LoRA",
        "voice_model": "ElevenLabs eleven_v4",
        "voice_id": "r1KmysJdVYZjJCm4mL3b",
        "shots": SHOT_COUNT,
        "shot_seconds": SHOT_SECONDS,
        "shot_start_gap": SHOT_GAP,
        "slide_pages": [1, 3, 3, 3, 2],
        "scene_start_seconds": [round(i * START_GAP, 6) for i in range(5)],
    }
    (WORK / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Prepared {SHOT_COUNT} audio references and prompts in {WORK}")


def render_slides() -> None:
    import pymupdf

    if not SOURCE_PDF.exists():
        raise FileNotFoundError(SOURCE_PDF)
    slides = H3 / "slides"
    slides.mkdir(exist_ok=True)
    document = pymupdf.open(SOURCE_PDF)
    for i, page in enumerate(document, 1):
        page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).save(
            slides / f"page{i}.png"
        )


def stitch_green(
    clips_dir: Path | None = None,
    include_audio: bool = False,
    output: Path | None = None,
) -> Path:
    clips = [(clips_dir or WORK / "clips") / f"shot{i:02}.webm"
             for i in range(1, SHOT_COUNT + 1)]
    for clip in clips:
        if not clip.exists():
            raise FileNotFoundError(clip)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for clip in clips:
        cmd += ["-i", str(clip)]
    filters = [f"[{i}:v]setpts=PTS-STARTPTS,fps=24,format=yuv420p[v{i}]"
               for i in range(SHOT_COUNT)]
    if include_audio:
        filters += [
            f"[{i}:a]aresample=48000,atrim=0:{SHOT_SECONDS},asetpts=PTS-STARTPTS[a{i}]"
            for i in range(SHOT_COUNT)
        ]
    previous = "v0"
    for i in range(1, SHOT_COUNT):
        label = f"x{i}"
        filters.append(
            f"[{previous}][v{i}]xfade=transition=fade:duration=0.125:"
            f"offset={i * SHOT_GAP:.3f}[{label}]"
        )
        previous = label
    if include_audio:
        previous_audio = "a0"
        for i in range(1, SHOT_COUNT):
            label = f"ax{i}"
            filters.append(
                f"[{previous_audio}][a{i}]acrossfade=d=0.125:c1=tri:c2=tri[{label}]"
            )
            previous_audio = label
    output = output or WORK / "case3_green_stitched.mp4"
    command = cmd + ["-filter_complex", ";".join(filters), "-map", f"[{previous}]",
                     "-t", f"{TOTAL_SECONDS}", "-c:v", "libx264",
                     "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]
    if include_audio:
        command += ["-map", f"[{previous_audio}]", "-c:a", "aac", "-b:a", "192k"]
    else:
        command += ["-an"]
    run(*(command + [str(output)]))
    return output


def composite_timed(
    green_video: Path,
    audio_path: Path | None = None,
    output: Path | None = None,
    slide_plan: tuple[tuple[float, int], ...] | None = None,
    scratch_dir: Path | None = None,
    track_display: bool = False,
) -> Path:
    slide_plan = slide_plan or tuple(
        (i * START_GAP, n) for i, n in enumerate((1, 3, 3, 3, 2))
    )
    starts = [start for start, _ in slide_plan]
    slides = [cv2.imread(str(H3 / "slides" / f"page{n}.png"))
              for _, n in slide_plan]
    if any(slide is None for slide in slides):
        raise RuntimeError("Missing source slide render")
    capture = cv2.VideoCapture(str(green_video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 24.0
    ok, first = capture.read()
    if not ok:
        raise RuntimeError("Green video has no frames")
    rect = detect_chroma_display(first) if track_display else detect_green_rect(first)
    if rect is None:
        raise RuntimeError("MiniMax did not retain the green display")
    replacements: dict[tuple[int, int, int], np.ndarray] = {}

    def replacement(slide_index: int, w: int, h: int) -> np.ndarray:
        key = (slide_index, w, h)
        if key in replacements:
            return replacements[key]
        slide = slides[slide_index]
        sh, sw = slide.shape[:2]
        scale = min(w / sw, h / sh) * 0.94
        patch = np.full((h, w, 3), (30, 30, 35), dtype=np.uint8)
        resized = cv2.resize(slide, (round(sw * scale), round(sh * scale)),
                             interpolation=cv2.INTER_AREA)
        rh, rw = resized.shape[:2]
        patch[(h-rh)//2:(h-rh)//2+rh, (w-rw)//2:(w-rw)//2+rw] = resized
        replacements[key] = patch
        return patch
    scratch_dir = scratch_dir or WORK
    scratch_dir.mkdir(parents=True, exist_ok=True)
    noaudio = scratch_dir / "case3_slides_noaudio.mp4"
    writer = cv2.VideoWriter(str(noaudio), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (first.shape[1], first.shape[0]))
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame_no = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        scene_index = max(0, bisect_right(starts, frame_no / fps) - 1)
        if track_display:
            rect = detect_chroma_display(frame) or rect
        x, y, w, h = rect
        if track_display and w < frame.shape[1] * 0.45:
            # MiniMax sometimes reframes the presenter as a close-up, leaving
            # only a vertical slice of the screen. Keep the presenter and give
            # the source slide a full-size split-screen panel instead.
            panel_x = round(frame.shape[1] * 0.36)
            panel_top = 20
            panel_right = frame.shape[1] - 12
            panel_bottom = frame.shape[0] - 20
            frame[:, panel_x:] = (34, 31, 29)
            frame[panel_top:panel_bottom, panel_x + 12:panel_right] = replacement(
                scene_index, panel_right - panel_x - 12,
                panel_bottom - panel_top,
            )
            writer.write(frame)
            frame_no += 1
            continue
        alpha = _soft_green_mask(frame, rect)[y:y+h, x:x+w, None]
        roi = frame[y:y+h, x:x+w]
        frame[y:y+h, x:x+w] = (
            alpha * replacement(scene_index, w, h).astype(np.float32)
            + (1.0 - alpha) * roi.astype(np.float32)
        ).astype(np.uint8)
        _despill_green(frame, rect, band=30)
        writer.write(frame)
        frame_no += 1
    capture.release()
    writer.release()
    output = output or H3 / "case3_full_h3_elevenlabs_v4.mp4"
    run("ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(noaudio), "-i", str(audio_path or WORK / "case3_full_voice.wav"),
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-preset", "medium",
        "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
        "-t", f"{TOTAL_SECONDS}", "-movflags", "+faststart", str(output))
    print(f"Wrote {output} ({duration(output):.3f}s, {frame_no} frames)")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "assemble"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
        render_slides()
    else:
        composite_timed(stitch_green())
