"""Freeze approved case 1 substyle-1 keyframes and prepare H3 shot prompts."""

from __future__ import annotations

import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "_storage/three_use_case_demos/case1_substyles"
REVIEW = BASE / "minimal"
RENDER = BASE / "minimal_v2"


def storyboard_rows():
    for line in (REVIEW / "storyboard_v2.md").read_text(encoding="utf-8").splitlines():
        if not line.startswith("| "):
            continue
        cols = [part.strip() for part in line.strip("|").split("|")]
        if len(cols) == 6 and cols[0][:2].isdigit():
            yield int(cols[0][:2]), cols


def main() -> None:
    images = RENDER / "images"
    prompts = RENDER / "prompts"
    images.mkdir(parents=True, exist_ok=True)
    prompts.mkdir(parents=True, exist_ok=True)
    manifest = []
    for number, cols in storyboard_rows():
        scene, shot = (number - 1) // 3 + 1, (number - 1) % 3 + 1
        base = f"scene{scene}_shot{shot}"
        opening = REVIEW / "preview_images" / f"shot{number:02d}.png"
        closing = REVIEW / "preview_end_images" / f"shot{number:02d}_end.png"
        for source, target in (
            (opening, images / f"{base}_start.png"),
            (closing, images / f"{base}_end.png"),
        ):
            if not source.is_file():
                raise FileNotFoundError(source)
            if not target.exists():
                shutil.copy2(source, target)
        motion = cols[3]
        prompt = (
            "subject_definitions:\n"
            "<Picture 1> is the precise approved opening frame. "
            "<Picture 2> is the precise approved closing frame.\n\n"
            "summary:\n"
            "One continuous five-second animated educational illustration. "
            "Flat editorial 2D line art, charcoal outlines, amber and teal "
            "accents, exactly the same aesthetic as both supplied images. "
            "Begin with the objects and composition in <Picture 1>. "
            "Progress smoothly and clearly until the objects reach <Picture 2>. "
            f"The visible action is: {motion} "
            "Make the foreground action noticeably animated throughout the shot. "
            "Move the specified cards, hands, graph marks, tools or other objects; "
            "do not merely drift the whole frame. Preserve character identity, "
            "object meaning and the scene's color scheme. No duplicated people "
            "or objects, no flickering, no sudden cuts, no invented text, "
            "no visible letters, numbers, captions, labels, logos or subtitles. "
            "The bottom area remains clear for subtitles.\n"
        )
        (prompts / f"{base}_fl2va.txt").write_text(prompt, encoding="utf-8")
        manifest.append({
            "number": number, "scene": scene, "shot": shot,
            "timing": cols[0], "narration_cue": cols[1],
            "motion": motion, "title": cols[5].strip("*"),
            "start": str(images / f"{base}_start.png"),
            "end": str(images / f"{base}_end.png"),
        })
    if len(manifest) != 15:
        raise ValueError(f"Expected 15 shots, found {len(manifest)}")
    (RENDER / "render_manifest.json").write_text(json.dumps({
        "source": str(REVIEW / "storyboard_v2.md"),
        "model": "/srv/models/minimax/gguf/minimax_h3_fl2va_pruned-Q4_K.gguf",
        "mode": "fl2va", "seconds_per_render": 5,
        "shots": manifest,
    }, indent=2), encoding="utf-8")
    print(f"Prepared {len(manifest)} shots in {RENDER}")


if __name__ == "__main__":
    main()
