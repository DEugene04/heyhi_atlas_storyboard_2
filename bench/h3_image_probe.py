#!/usr/bin/env python3
"""
Why does H3-Image return the style sheet instead of a scene? Make one start frame four ways from the same sheet
and scene (about a minute each) so the prompt part that triggers the copy shows. Run on the GPU box after
bench/h3_image_compare.py made the `<id>_h3image` sheet.

    python -m bench.h3_image_probe fs_636ba18b scene1_shot1

Writes <out>/<variant>.png (default ~/h3_probe) and prints each sd-cli command.
  full      exactly what h3_image_compare sends for a start frame (sheet attached)
  short     sheet attached, one-sentence prompt: style guide only + the scene
  short_style  as short, plus the project's style text
  no_ref    the scene and style as text only, no sheet
"""
from __future__ import annotations

import argparse
import base64
import sys
from pathlib import Path

from bench import h3_three_frame_pipeline as h3
from bench.h3_image_compare import (DEFAULT_DIFFUSION, DEFAULT_LLM, DEFAULT_SD_CLI, DEFAULT_SIZE, DEFAULT_VAE,
                                    FS_ROOT, SUFFIX, H3ImageClient)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    ap.add_argument("scene")
    ap.add_argument("--out", type=Path, default=Path.home() / "h3_probe")
    ap.add_argument("--size", default=DEFAULT_SIZE)
    ap.add_argument("--seed", type=int, default=900)
    ap.add_argument("--gpu", default="0")
    a = ap.parse_args(argv)
    project = FS_ROOT / f"{a.project}{SUFFIX}"
    sheet = h3.sheet_path(project)
    if not sheet.is_file():
        print(f"Error: no H3 style sheet at {sheet}: run bench.h3_image_compare first", file=sys.stderr)
        return 2
    data = h3.load_manifest(project / "manifest.json")
    scene = next((s for s in data["scenes"] if s["id"] == a.scene), None)
    if scene is None:
        print(f"Error: unknown scene {a.scene}", file=sys.stderr)
        return 2
    description, style = scene["start"].strip(), data["style"].strip()
    short = (f"Use <Picture 1> only as a style guide. Draw a completely new scene: {description} "
             "Do not reproduce the page layout.")
    variants = {
        "full": (h3.image_prompt(data, scene, "start"), [sheet]),
        "short": (short, [sheet]),
        "short_style": (f"{short} Style: {style}", [sheet]),
        "no_ref": (f"Style: {style}\nScene: {description}", []),
    }
    client = H3ImageClient(DEFAULT_SD_CLI, DEFAULT_DIFFUSION, DEFAULT_VAE, DEFAULT_LLM, a.seed, a.gpu)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, (prompt, refs) in variants.items():
        result = client._run(prompt, a.size, [str(r) for r in refs])
        target = a.out / f"{a.project}_{a.scene}_{name}.png"
        target.write_bytes(base64.b64decode(result.data[0].b64_json))
        print(f"Saved {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
