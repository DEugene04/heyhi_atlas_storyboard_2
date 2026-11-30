"""Align the exact ElevenLabs narration and burn subtitles into demo videos."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import textwrap
import time

import requests

from bench.assemble_full_h3_demos import H3, MAX_SPEECH_SECONDS, START_GAP, duration


ALIGN_API = "https://api.elevenlabs.io/v1/forced-alignment"


def align(
    case_id: str,
    scene: dict,
    key: str,
    voice_dir: Path | None = None,
    output_dir: Path | None = None,
) -> list[dict]:
    output_dir = output_dir or H3 / "alignment"
    output_dir.mkdir(parents=True, exist_ok=True)
    name = f"{case_id}_scene{scene['scene']}"
    path = output_dir / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["words"]
    mp3 = (voice_dir or H3 / "elevenlabs_v4") / f"{name}.mp3"
    for attempt in range(3):
        with mp3.open("rb") as source:
            response = requests.post(
                ALIGN_API, headers={"xi-api-key": key},
                data={"text": scene["narration"]},
                files={"file": (mp3.name, source, "audio/mpeg")}, timeout=120,
            )
        if response.status_code == 200:
            result = response.json()
            if not result.get("words"):
                raise RuntimeError(f"No words aligned for {name}")
            path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            return result["words"]
        if response.status_code not in (429, 500, 502, 503, 504) or attempt == 2:
            raise RuntimeError(f"{name}: HTTP {response.status_code} {response.text[:400]}")
        time.sleep(3 * 2 ** attempt)
    raise AssertionError("unreachable")


def stamp(value: float) -> str:
    ms = round(max(0, value) * 1000)
    hours, ms = divmod(ms, 3_600_000)
    minutes, ms = divmod(ms, 60_000)
    seconds, ms = divmod(ms, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02},{ms:03}"


def subtitle(words: list[dict]) -> str:
    text = " ".join(str(word["text"]).strip() for word in words)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return "\n".join(textwrap.wrap(text, width=42, break_long_words=False))


def make_srt(
    case_id: str,
    key: str,
    voice_dir: Path | None = None,
    narration_path: Path | None = None,
    output: Path | None = None,
) -> Path:
    scenes = json.loads(
        (narration_path or H3.parent / "narration.json").read_text(encoding="utf-8")
    )[case_id]
    cues: list[tuple[float, float, str]] = []
    for scene_index, scene in enumerate(scenes):
        name = f"{case_id}_scene{scene['scene']}"
        words = [w for w in align(
            case_id, scene, key, voice_dir=voice_dir,
            output_dir=output.parent / "alignment" if output else None,
        ) if str(w["text"]).strip()]
        tempo = max(
            1.0,
            duration((voice_dir or H3 / "elevenlabs_v4") / f"{name}.mp3")
            / MAX_SPEECH_SECONDS,
        )
        offset = scene_index * START_GAP
        group: list[dict] = []
        for word in words:
            group.append(word)
            elapsed = (float(word["end"]) - float(group[0]["start"])) / tempo
            end_of_sentence = str(word["text"]).rstrip().endswith((".", "!", "?"))
            if len(group) >= 7 or elapsed >= 2.8 or (end_of_sentence and len(group) >= 3):
                cues.append((offset + float(group[0]["start"]) / tempo,
                             offset + float(group[-1]["end"]) / tempo + 0.12,
                             subtitle(group)))
                group = []
        if group:
            cues.append((offset + float(group[0]["start"]) / tempo,
                         offset + float(group[-1]["end"]) / tempo + 0.12,
                         subtitle(group)))
    for i in range(len(cues) - 1):
        start, end, content = cues[i]
        cues[i] = (start, min(end, cues[i + 1][0] - 0.02), content)
    output = output or H3 / f"{case_id}_subtitles.srt"
    lines = []
    for i, (start, end, content) in enumerate(cues, 1):
        lines += [str(i), f"{stamp(start)} --> {stamp(end)}", content, ""]
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {output} ({len(cues)} cues)")
    return output


def burn(
    case_id: str,
    srt: Path,
    source: Path | None = None,
    output: Path | None = None,
) -> Path:
    video = source or H3 / f"{case_id}_full_h3_elevenlabs_v4.mp4"
    output = output or H3 / f"{case_id}_full_h3_subtitled.mp4"
    style = ("FontName=Arial,FontSize=19,PrimaryColour=&H00FFFFFF,"
             "OutlineColour=&H00000000,BorderStyle=1,Outline=2,"
             "Shadow=1,Alignment=2,MarginV=34")
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", video.name,
        "-vf", f"scale=1280:720:flags=lanczos,subtitles={srt.name}:force_style='{style}'",
        "-c:v", "libx264", "-preset", "medium", "-crf", "19",
        "-c:a", "copy", "-movflags", "+faststart", output.name,
    ], cwd=H3, check=True)
    print(f"Wrote {output}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("case1", "case2", "case3"))
    parser.add_argument("--srt-only", action="store_true")
    args = parser.parse_args()
    key = os.environ.get("ELEVENLABS_API_KEY")
    native_ready = (
        args.case == "case3"
        and (H3 / "case3_full_h3_native_audio.mp4").is_file()
        and (H3 / "case3_native_audio_subtitles.srt").is_file()
    )
    if not key and not native_ready:
        parser.error("Set ELEVENLABS_API_KEY")
    for case_id in ((args.case,) if args.case else ("case1", "case2")):
        native_video = H3 / "case3_full_h3_native_audio.mp4"
        native_srt = H3 / "case3_native_audio_subtitles.srt"
        if case_id == "case3" and native_video.is_file() and native_srt.is_file():
            srt = native_srt
            source = native_video
        else:
            srt = make_srt(case_id, key)
            source = None
        if not args.srt_only:
            burn(case_id, srt, source=source)
