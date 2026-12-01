"""Build a Frame slice storyboard from a folder of finished start/end frames and prompts.

Expected layout (what you placed in _storage/h3_slice_frame):
    <folder>/images/<id>_start.png   <folder>/images/<id>_end.png   <folder>/prompt/<id>_<anything>.txt (or <id>.txt)

Each <id> becomes one 'pair' shot (one clip, start -> end) whose video prompt is the
text file, read as is. The result is <folder>/manifest.json, so the folder itself is
the project output directory:

    python bench/pairs_from_folder.py _storage/h3_slice_frame
    python bench/h3_three_frame_pipeline.py render --manifest _storage/h3_slice_frame/manifest.json \
        --output-dir _storage/h3_slice_frame --resolution 768P --steps 12 --execute
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def natural_key(text: str) -> list:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", text)]


def build(folder: Path) -> dict:
    images, prompts = folder / "images", folder / "prompt"
    ids = sorted({p.name[: -len("_start.png")] for p in images.glob("*_start.png")}
                 | {p.name[: -len("_end.png")] for p in images.glob("*_end.png")}, key=natural_key)
    if not ids:
        raise ValueError(f"No *_start.png / *_end.png images in {images}")
    scenes, problems = [], []
    for sid in ids:
        for phase in ("start", "end"):
            if not (images / f"{sid}_{phase}.png").is_file():
                problems.append(f"{sid}: missing {phase} image")
        found = sorted({*prompts.glob(f"{sid}_*.txt"), *prompts.glob(f"{sid}.txt")})
        if len(found) != 1:
            problems.append(f"{sid}: expected one prompt file {sid}_*.txt, found {len(found)}")
            continue
        text = found[0].read_text(encoding="utf-8").strip()
        if not text:
            problems.append(f"{sid}: prompt file {found[0].name} is empty")
            continue
        scenes.append({"id": sid, "title": sid, "shape": "pair", "upload": ["start", "end"],
                       "video_prompt_a": text})
    if problems:
        raise ValueError("; ".join(problems))
    return {"style": "", "scenes": scenes}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--force", action="store_true", help="Overwrite an existing manifest.json")
    args = parser.parse_args()
    target = args.folder / "manifest.json"
    try:
        if target.exists() and not args.force:
            raise ValueError(f"{target} exists; pass --force to overwrite it")
        manifest = build(args.folder)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    target.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {target}: {len(manifest['scenes'])} shots")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
