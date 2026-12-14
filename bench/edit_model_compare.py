#!/usr/bin/env python3
"""
Qwen-Image-Edit-2511 and FLUX.2 [dev] on a frame-slice project's middle and end frames, next to the gpt-image-2
ones. Run it on the GPU box. Same harness as `h3_image_compare`: the original project is never written to, a
sibling project is made, the pipeline's own `sheet` and `frames` stages run into it (a middle frame edits its start,
an end frame edits that middle), and `compare.html` shows gpt-image-2 on the left, this model on the right.

    Test 1, chained from the start: the model makes its own start frame, then edits it into the middle, then that
    into the end. FLUX.2 draws the start frame with the gpt-image-2 style sheet as a style guide. Qwen uses two
    models: Qwen-Image (text to image) draws the start frame from the style text, the character design and the
    scene, with no sheet, and Qwen-Image-Edit-2511 makes the middle and end.
        python -m bench.edit_model_compare qwen  fs_636ba18b --execute --reuse sheet --prompts bench/frame_edit_prompts_v3.json
        python -m bench.edit_model_compare flux2 fs_636ba18b --execute --reuse sheet --prompts bench/frame_edit_prompts_v3.json

    Test 2, gpt-image-2 start frames: the model only makes the middle and the end frames.
        python -m bench.edit_model_compare qwen  fs_636ba18b --execute --reuse sheet --reuse start --prompts ...
        python -m bench.edit_model_compare flux2 fs_636ba18b --execute --reuse sheet --reuse start --prompts ...

The result goes to `<id>_<model>_chain` (test 1) or `<id>_<model>_gptstart` (test 2) unless `--suffix` says otherwise.
Without `--execute` it only lists what would be made. Finished images are kept, so a stopped run resumes.
`--scene` (repeatable) limits it to some scenes. `--prompts` is the JSON of reworded frame descriptions.

Weights: `/srv/models/qwen-image-edit-2511` (Q8_0 GGUF, qwen_2.5_vl_7b text encoder, VAE), `/srv/models/qwen-image`
(Qwen-Image Q8_0 GGUF: same VAE and encoder as the edit model, so only this one file) and `/srv/models/flux2-dev`
(city96 Q4_K_M GGUF, Mistral Small 3.2 24B Q4_K_M encoder). Neither text encoder is pinned to the CPU: with FLUX.2
that made edits ignore the instruction. Each needs one GPU with about 34 GB free.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from bench import h3_image_compare as compare

MODELS = {
    "qwen": {
        "label": "Qwen-Image-Edit-2511 Q8_0", "dir": os.environ.get("QWEN_EDIT_MODELS", "/srv/models/qwen-image-edit-2511"),
        "diffusion": "qwen-image-edit-2511-Q8_0.gguf", "vae": "qwen_image_vae.safetensors", "llm": "qwen_2.5_vl_7b.safetensors",
        "flags": ["--model-args", "qwen_image_zero_cond_t=true", "--cfg-scale", "2.5", "--sampling-method", "euler",
                  "--flow-shift", "3", "--steps", "28"],
    },
    "flux2": {
        "label": "FLUX.2 [dev] Q4_K_M", "dir": os.environ.get("FLUX2_MODELS", "/srv/models/flux2-dev"),
        "diffusion": "flux2-dev-Q4_K_M.gguf", "vae": "ae.safetensors",
        "llm": "Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf",
        "flags": ["--cfg-scale", "1.0", "--sampling-method", "euler", "--steps", "28"],
    },
}


QWEN_DRAW = Path(os.environ.get("QWEN_T2I_MODEL", "/srv/models/qwen-image/qwen-image-Q8_0.gguf"))
QWEN_DRAW_FLAGS = ["--cfg-scale", "2.5", "--sampling-method", "euler", "--flow-shift", "3", "--steps", "28"]


class QwenTwoModelClient:
    """Qwen draws with one model and edits with another. A start frame (the pipeline sends it with the style sheet
    attached) is drawn by the text-to-image model from the style text, the character designs and the scene; the sheet
    is not used. Every other call: a middle or end frame goes to the edit model; the sheet itself to the drawing one."""

    def __init__(self, draw: compare.SdCliClient, edit: compare.SdCliClient):
        self.draw, self.editor, self.characters = draw, edit, []
        self.images = self

    def use_project(self, data: dict) -> None:
        self.characters = [c.strip() for c in data.get("sheet", {}).get("characters", [])]

    def draw_prompt(self, prompt: str) -> str:
        found = re.search(r"Style: (.+)\nScene: (.+)", prompt)      # the pipeline ends a start prompt with these
        if found is None:
            raise ValueError("a start frame prompt has no 'Style:' and 'Scene:' lines to draw from")
        style, scene = found.group(1), found.group(2)
        characters = "".join(f"Character {c}\n" for c in self.characters)
        return f"Style: {style.strip()}\n{characters}Scene: {scene.strip()}"

    def generate(self, **kwargs):
        return self.draw.generate(**kwargs)

    def edit(self, *, model: str, image: list, prompt: str, size: str, quality: str):
        if compare.SHEET_START_MARKER in prompt and compare.PEOPLE_MARKER not in prompt:
            return self.draw.generate(model=model, prompt=self.draw_prompt(prompt), size=size, quality=quality)
        return self.editor.edit(model=model, image=image, prompt=prompt, size=size, quality=quality)


def sd_cli_command(sd_cli: Path, spec: dict, diffusion: Path, seed: int) -> tuple[list[str], list[Path]]:
    root = Path(spec["dir"])
    files = [diffusion, root / spec["vae"], root / spec["llm"]]
    cmd = [str(sd_cli), "--diffusion-model", str(files[0]), "--vae", str(files[1]), "--llm", str(files[2]),
           *spec["flags"], "--seed", str(seed)]
    return cmd, files


def make_client(name: str, sd_cli: Path, seed: int, gpu: str, execute: bool, draw_model: Path):
    spec = MODELS[name]
    cmd, files = sd_cli_command(sd_cli, spec, Path(spec["dir"]) / spec["diffusion"], seed)
    needed = [sd_cli, *files]
    client = compare.SdCliClient(cmd, gpu, "Image {}")
    if name == "qwen":
        draw_cmd, _ = sd_cli_command(sd_cli, {**spec, "flags": QWEN_DRAW_FLAGS}, draw_model, seed)
        client = QwenTwoModelClient(compare.SdCliClient(draw_cmd, gpu, "Image {}"), client)
        needed.append(draw_model)
    missing = [p for p in needed if not p.is_file()]
    if execute and missing:
        raise FileNotFoundError("missing: " + ", ".join(str(p) for p in missing))
    return client


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=sorted(MODELS))
    ap.add_argument("projects", nargs="+", help="project ids, e.g. fs_636ba18b")
    ap.add_argument("--execute", action="store_true", help="run the model (without it, only list what would be made)")
    ap.add_argument("--scene", action="append", default=[], help="only this scene id; repeatable")
    ap.add_argument("--reuse", action="append", default=[], choices=["sheet", "start"],
                    help="take the gpt-image-2 style sheet / start frames instead of making them; repeatable")
    ap.add_argument("--prompts", type=Path, help="JSON {'<scene id>_<phase>': description} of reworded frames")
    ap.add_argument("--suffix", help="default: _<model>_chain, or _<model>_gptstart with --reuse start")
    ap.add_argument("--size", default="1536x864", help="WxH, the size of the gpt-image-2 frames")
    ap.add_argument("--seed", type=int, default=900)
    ap.add_argument("--gpu", default="1", help="CUDA_VISIBLE_DEVICES for sd-cli (check nvidia-smi: about 34 GB free)")
    ap.add_argument("--sd-cli", type=Path, default=compare.DEFAULT_SD_CLI)
    ap.add_argument("--t2i-model", type=Path, default=QWEN_DRAW, help="Qwen only: the text-to-image GGUF (default %(default)s)")
    a = ap.parse_args(argv)
    try:
        suffix = a.suffix or f"_{a.model}_{'gptstart' if 'start' in a.reuse else 'chain'}"
        prompts = json.loads(a.prompts.read_text(encoding="utf-8")) if a.prompts else None
        client = make_client(a.model, a.sd_cli, a.seed, a.gpu, a.execute, a.t2i_model)
        compare.run_projects(client, a.projects, a.scene, a.execute, a.size, suffix, MODELS[a.model]["label"],
                             prompts, tuple(a.reuse))
        return 0
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
