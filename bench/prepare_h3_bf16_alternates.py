"""Prepare visual prompts for the three alternate BF16 H3 demos."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "_storage/three_use_case_demos/bf16_six_videos"
NARRATION = json.loads((BASE / "alternate_narration.json").read_text(encoding="utf-8"))
CASE3_LINES = tuple(item["narration"] for item in NARRATION["case3"])


def prepare() -> None:
    prompts = BASE / "alternate_prompts"
    prompts.mkdir(parents=True, exist_ok=True)
    for case in ("case1", "case2"):
        style = (
            "Bright tactile paper-craft stop-motion in a sunlit innovation workshop, "
            "with a young Southeast Asian woman in a rust-orange jumpsuit."
            if case == "case1" else
            "Bright dimensional science-museum animation in daylight, with a "
            "young South Asian male educator in a teal overshirt."
        )
        for item in NARRATION[case]:
            number = item["scene"]
            content = (
                "subject_definitions:\n"
                "<Picture 1> is the supplied start-image composition and character reference.\n"
                "<Audio 1> is the English narrator voice and timing reference.\n\n"
                "summary:\n"
                f"{style} Preserve the same character, background, arrangement, and "
                "icon meaning shown in <Picture 1>. One continuous educational "
                "animation shot, smooth restrained motion, no camera cuts.\n\n"
                "detailed_description:\n"
                "Objects in the reference gently come to life to illustrate this "
                f"narration: {item['narration']} The protagonist gestures naturally "
                "toward the central idea. Existing objects move in clear stages. "
                "Preserve object counts and positions; do not invent extra diagrams.\n\n"
                "overall_soundscape:\n"
                "One calm English female narrator, timbre inspired by <Audio 1>. "
                "Clean spoken narration only. No other voices, music, or sound effects.\n\n"
                "non_diegetic_music:\nN/A\n\n"
                "Do not render letters, words, numbers, subtitles, labels, or logos.\n"
            )
            (prompts / f"{case}_scene{number}.txt").write_text(content, encoding="utf-8")
        short_motions = (
            (
                "The researcher notices a customer's unmet need at the workbench.",
                "One blank idea card comes into focus among the prototypes.",
                "The promising idea card moves through the existing decision gate.",
            ) if case == "case1" else (
                "Past weather observation icons illuminate in a clear sequence.",
                "Light pulses gently inside the existing pattern-learning machine.",
                "A new weather card enters the trained model and a rain icon appears.",
            )
        )
        for shot, motion in enumerate(short_motions, 1):
            short = (
                "subject_definitions:\n"
                "<Picture 1> is the exact visual reference for this shot.\n"
                "<Audio 1> is the English female narration reference.\n\n"
                "summary:\n"
                f"One continuous five-second shot. {style} "
                "Preserve the character, workshop or museum, objects, camera "
                "framing, and lighting from <Picture 1>. " + motion + " "
                "Motion is smooth and restrained; no cuts or camera moves. "
                "The background remains clear and the icons remain pictograms. "
                "No visible words, letters, numbers, labels, subtitles, or logos.\n\n"
                "overall_soundscape:\nOne calm English female narrator with the "
                "timbre of <Audio 1>. No other voices, music, or sound effects.\n"
            )
            (prompts / f"{case}_scene2_shot{shot}.txt").write_text(short, encoding="utf-8")
    for number, line in enumerate(CASE3_LINES, 1):
        gesture = (
            "She makes one subtle open-hand gesture toward the screen."
            if number % 3 == 1 else
            "She looks at the screen briefly and returns to the camera."
            if number % 3 == 2 else
            "She keeps her hands relaxed and speaks directly to camera."
        )
        content = (
            "subject_definitions:\n"
            "<Picture 1> shows a short-haired East Asian female educator at left "
            "and a flat chroma green presentation screen at right.\n"
            "<Audio 1> is the voice timbre reference for her English speech.\n\n"
            "summary:\n"
            "One continuous locked-off shot in a warm, sunlit wood-paneled learning "
            "studio. Preserve the new presenter and her clothing exactly as in "
            "<Picture 1>. She speaks to the camera with natural lip movement. "
            "The large display remains uniformly vivid green, with crisp straight "
            "edges and no content, reflections, or occlusion. No cuts.\n\n"
            "detailed_description:\n"
            f"[Shot 1] {gesture} (S1) She says clearly in English: "
            f"<d>[English] {line}</d> After the line, her lips close naturally.\n\n"
            "overall_soundscape:\n"
            "Clear native generated speech in the same female voice timbre as "
            "<Audio 1>. No background music, sound effects, or other voices.\n\n"
            "non_diegetic_music:\nN/A\n\n"
            "No visible text, letters, captions, subtitles, or logos.\n"
        )
        (prompts / f"case3_shot{number:02}.txt").write_text(content, encoding="utf-8")
    (BASE / "alternate_manifest.json").write_text(
        json.dumps({
            "case1": "paper-craft innovation workshop",
            "case2": "daylight science museum",
            "case3": "new educator in warm presentation studio, same source slides",
            "narration": "new script, same source material and topic",
            "music": "one unique ElevenLabs Music v2.5 bed per case; shared across variants",
        }, indent=2), encoding="utf-8",
    )
    print(f"Prepared 22 prompts in {prompts}")


def duration(path: Path) -> float:
    return float(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path),
    ], text=True).strip())


def prepare_audio() -> None:
    voice = BASE / "alternate_voice"
    refs = BASE / "alternate_voice_refs"
    refs.mkdir(parents=True, exist_ok=True)
    for case in ("case1", "case2"):
        source = voice / f"{case}_scene2.mp3"
        tempo = max(1.0, duration(source) / 11.5)
        adjusted = refs / f"{case}_scene2_adjusted.wav"
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(source), "-af", f"atempo={tempo:.6f},apad=whole_dur=15.375",
            "-t", "15.375", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
            str(adjusted),
        ], check=True)
        for shot in range(1, 4):
            subprocess.run([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-ss", str((shot - 1) * 3.2), "-i", str(adjusted),
                "-t", "5.125", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
                str(refs / f"{case}_scene2_shot{shot}.wav"),
            ], check=True)
    for number in range(1, 13):
        source = voice / f"case3_scene{number}.mp3"
        tempo = max(1.0, duration(source) / 4.6)
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(source), "-af", f"atempo={tempo:.6f},apad=whole_dur=5.125",
            "-t", "5.125", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
            str(refs / f"case3_shot{number:02}.wav"),
        ], check=True)
    print(f"Prepared alternate voice references in {refs}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prompts", "audio"), nargs="?", default="prompts")
    args = parser.parse_args()
    prepare() if args.action == "prompts" else prepare_audio()
