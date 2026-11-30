"""Transcribe H3 dialogue clips and subtitle the speech they actually contain."""

from __future__ import annotations

import argparse
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import subprocess
import textwrap
import wave

import numpy as np

from bench.build_case3_h3_native_audio import LINES, WORK


CLIPS = WORK / "native_audio_clips"
SHOT_GAP = 5.0
# Reviewed against the scripted lines and a second transcription pass. Whisper
# split or misheard these short phrases; keep its timing but correct the text.
MANUAL_CUE_OVERRIDES = {
    16: "project moves toward launch.",
    17: "After launch, the portfolio monitors results and",
    18: "uses a plan-do-check-act loop.",
    21: "Align to strategy, explore opportunities,",
}


def normalize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def stamp(value: float) -> str:
    ms = round(max(0.0, value) * 1000)
    hours, ms = divmod(ms, 3_600_000)
    minutes, ms = divmod(ms, 60_000)
    seconds, ms = divmod(ms, 1_000)
    return f"{hours:02}:{minutes:02}:{seconds:02},{ms:03}"


def audit(
    available_only: bool = False,
    clips_dir: Path | None = None,
    out_dir: Path | None = None,
    narration_path: Path | None = None,
) -> None:
    from faster_whisper import WhisperModel

    clips_dir = clips_dir or CLIPS
    out_dir = out_dir or WORK
    out_dir.mkdir(parents=True, exist_ok=True)
    expected_lines = (
        tuple(item["narration"] for item in json.loads(
            narration_path.read_text(encoding="utf-8")
        )["case3"])
        if narration_path else LINES
    )
    model = WhisperModel("base", device="cpu", compute_type="int8")
    results = []
    cues = []
    for i, expected in enumerate(expected_lines, 1):
        clip = clips_dir / f"shot{i:02}.webm"
        if not clip.exists():
            if available_only:
                break
            raise FileNotFoundError(clip)
        wav = out_dir / f"shot{i:02}_native_for_audit.wav"
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(clip),
            "-vn", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav),
        ], check=True)
        with wave.open(str(wav), "rb") as source:
            samples = np.frombuffer(
                source.readframes(source.getnframes()), dtype=np.int16
            ).astype(np.float32) / 32768.0
        segments, _ = model.transcribe(
            samples, language="en", beam_size=5, word_timestamps=True,
            condition_on_previous_text=False,
        )
        segments = list(segments)
        actual = " ".join(segment.text.strip() for segment in segments).strip()
        score = SequenceMatcher(None, normalize(expected), normalize(actual)).ratio()
        words = [word for segment in segments for word in (segment.words or [])]
        results.append({
            "shot": i,
            "expected": expected,
            "transcribed": actual,
            "word_match_ratio": round(score, 3),
            "words": [
                {"text": word.word.strip(), "start": word.start, "end": word.end}
                for word in words
            ],
        })
        print(f"shot{i:02}: {score:.3f} {actual}")
        group = []
        for word in words:
            if not word.word.strip():
                continue
            group.append(word)
            elapsed = group[-1].end - group[0].start
            if len(group) >= 7 or elapsed >= 2.7 or (
                len(group) >= 3 and word.word.rstrip().endswith((".", "!", "?"))
            ):
                cues.append((
                    (i - 1) * SHOT_GAP + group[0].start,
                    (i - 1) * SHOT_GAP + min(5.0, group[-1].end) + 0.08,
                    " ".join(w.word.strip() for w in group),
                ))
                group = []
        if group:
            cues.append((
                (i - 1) * SHOT_GAP + group[0].start,
                (i - 1) * SHOT_GAP + min(5.0, group[-1].end) + 0.08,
                " ".join(w.word.strip() for w in group),
            ))
    (out_dir / "native_audio_audit.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    for index in range(len(cues) - 1):
        start, end, content = cues[index]
        cues[index] = (start, min(end, cues[index + 1][0] - 0.02), content)
    lines = []
    for index, (start, end, content) in enumerate(cues, 1):
        end = max(start + 0.1, min(60.0, end))
        if clips_dir == CLIPS:
            content = MANUAL_CUE_OVERRIDES.get(index, content)
        content = "\n".join(textwrap.wrap(content, width=42, break_long_words=False))
        lines += [str(index), f"{stamp(start)} --> {stamp(end)}", content, ""]
    output = (out_dir / "subtitles.srt" if clips_dir != CLIPS
              else WORK.parent / "case3_native_audio_subtitles.srt")
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {output} ({len(cues)} cues)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available-only", action="store_true")
    parser.add_argument("--clips-dir", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--narration-json", type=Path)
    args = parser.parse_args()
    audit(args.available_only, args.clips_dir, args.out_dir, args.narration_json)
