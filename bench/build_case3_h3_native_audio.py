"""Rebuild case 3 with MiniMax-H3's own dialogue and lip sync.

ElevenLabs v4 clips are still provided to Ref2VA as voice references. Each H3
prompt specifies the exact line to say; final audio comes from the H3 clips.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bench.assemble_full_h3_demos import H3
from bench.build_case3_h3_presenter import WORK, composite_timed, stitch_green


LINES = (
    "A building materials team sees an opportunity. The process starts with strategic direction.",
    "Customer, market, operational, and industry insights help identify where to act.",
    "The team explores the opportunity and tests a hypothesis.",
    "Steering helps decide whether the idea should advance and fit the wider portfolio.",
    "A strategic decision turns a selected idea into a project.",
    "The team develops it, and runs a proof of concept.",
    "It also tests whether the business model can work.",
    "If evidence supports progress, the project moves toward launch.",
    "After launch, the portfolio monitors results and uses a plan-do-check-act loop.",
    "The loop improves execution. The lesson is a sequence of decisions.",
    "Align to strategy, explore opportunities, and gate investment.",
    "Then develop the project and capture value.",
)


def prepare() -> None:
    prompts = WORK / "native_audio_prompts"
    prompts.mkdir(parents=True, exist_ok=True)
    for i, line in enumerate(LINES, 1):
        gesture = (
            "She gives a small open-hand gesture toward the green display."
            if i % 3 == 1 else
            "She glances briefly at the display and returns her gaze to camera."
            if i % 3 == 2 else
            "She keeps her hands relaxed and speaks directly to camera."
        )
        prompt = (
            "subject_definitions:\n"
            "<Picture 1> shows the professional female presenter at left and a flat green "
            "display placeholder at right.\n"
            "<Audio 1> is the voice timbre reference for the presenter's English dialogue.\n\n"
            "summary:\n"
            "One continuous locked-off studio shot. Preserve the presenter, navy suit, "
            "neutral gray room, and empty flat green display from <Picture 1>. The "
            "presenter's newly generated speech uses the voice timbre of <Audio 1>. "
            "She speaks the exact dialogue below, synchronized with her lips. The "
            "green display stays uniformly green with straight edges, unobstructed "
            "and in the same place. No cuts, music, titles, captions, logos, or "
            "other writing.\n\n"
            "detailed_description:\n"
            "[Shot 1] The presenter faces camera and speaks naturally with subtle "
            "facial movement. " + gesture + " (S1) She says clearly in English: "
            f"<d>[English] {line}</d> After the line, her lips close and she "
            "rests briefly while the camera holds steady.\n\n"
            "overall_soundscape:\n"
            "Clean, dry studio dialogue only. The generated female voice references "
            "<Audio 1> for timbre and accent. No background music or sound effects.\n\n"
            "non_diegetic_music:\nN/A\n"
        )
        (prompts / f"shot{i:02}.txt").write_text(prompt, encoding="utf-8")
    manifest = {
        "video_model": "MiniMax-H3 Ref2VA GGUF Q4_K + 4-step Turbo LoRA",
        "audio_source": "native MiniMax-H3 output",
        "voice_reference": "ElevenLabs v4 r1KmysJdVYZjJCm4mL3b",
        "voice_reference_exception": "shot10 uses shot01's clean-start reference from the same voice",
        "lines": list(LINES),
        "source_slide_pages": [1, 3, 3, 3, 2],
    }
    (WORK / "native_audio_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Prepared {len(LINES)} dialogue prompts in {prompts}")


def assemble() -> Path:
    green = stitch_green(
        clips_dir=WORK / "native_audio_clips", include_audio=True,
        output=WORK / "case3_green_native_audio.mp4",
    )
    return composite_timed(
        green, audio_path=green,
        output=H3 / "case3_full_h3_native_audio.mp4",
        slide_plan=((0.0, 1), (10.0, 3), (50.0, 2)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "assemble"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        assemble()
