"""Stitch five MiniMax-H3 clips with the exact ElevenLabs v4 scene audio."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
H3 = ROOT / "_storage/three_use_case_demos/h3_only"
CLIP_SECONDS = 12.208333
FADE_SECONDS = 0.25
START_GAP = CLIP_SECONDS - FADE_SECONDS
TOTAL_SECONDS = 5 * CLIP_SECONDS - 4 * FADE_SECONDS
MAX_SPEECH_SECONDS = 11.5


def duration(path: Path) -> float:
    result = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path),
    ], text=True)
    return float(result.strip())


def assemble(
    case_id: str,
    clips_dir: Path | None = None,
    output: Path | None = None,
    voice_dir: Path | None = None,
) -> Path:
    clips = []
    for i in range(1, 6):
        if clips_dir is not None:
            clean = clips_dir / f"scene{i}.mp4"
            clips.append(clean if clean.is_file() else clips_dir / f"scene{i}.webm")
        else:
            clean = H3 / "clips_clean" / f"{case_id}_scene{i}.mp4"
            clips.append(clean if clean.is_file() else H3 / "clips" / f"{case_id}_scene{i}.webm")
    voice_dir = voice_dir or H3 / "elevenlabs_v4"
    voices = [voice_dir / f"{case_id}_scene{i}.mp3" for i in range(1, 6)]
    for path in [*clips, *voices]:
        if not path.is_file():
            raise FileNotFoundError(path)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for clip, voice in zip(clips, voices):
        cmd += ["-i", str(clip), "-i", str(voice)]
    graph = []
    for i in range(5):
        graph.append(
            f"[{2*i}:v]setpts=PTS-STARTPTS,fps=24,"
            f"scale=1280:720:flags=lanczos,format=yuv420p[v{i}]"
        )
        tempo = max(1.0, duration(voices[i]) / MAX_SPEECH_SECONDS)
        delay = round(i * START_GAP * 1000)
        graph.append(
            f"[{2*i+1}:a]aresample=48000,atempo={tempo:.6f},"
            f"asetpts=PTS-STARTPTS,adelay={delay}|{delay}[a{i}]"
        )
    prev = "v0"
    for i in range(1, 5):
        label = f"x{i}"
        graph.append(
            f"[{prev}][v{i}]xfade=transition=fade:duration={FADE_SECONDS}:"
            f"offset={i*START_GAP:.6f}[{label}]"
        )
        prev = label
    graph.append(
        "".join(f"[a{i}]" for i in range(5))
        + f"amix=inputs=5:duration=longest:normalize=0,apad,atrim=0:{TOTAL_SECONDS:.6f}[aout]"
    )
    output = output or H3 / f"{case_id}_full_h3_elevenlabs_v4.mp4"
    cmd += [
        "-filter_complex", ";".join(graph), "-map", f"[{prev}]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "medium", "-crf", "19",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart", "-t", f"{TOTAL_SECONDS:.6f}", str(output),
    ]
    subprocess.run(cmd, check=True)
    print(f"Wrote {output} ({duration(output):.3f} seconds)")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("case1", "case2", "case3"))
    args = parser.parse_args()
    for case_id in ((args.case,) if args.case else ("case1", "case2")):
        assemble(case_id)
