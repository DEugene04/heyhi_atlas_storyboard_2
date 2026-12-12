#!/usr/bin/env python3
"""
Regenerate a frame-slice project's style sheet and frames with MiniMax-H3-Image (stable-diffusion.cpp), next to
the gpt-image-2 ones, so the two can be compared side by side. Run it on the GPU box.

For each project id the original project is never written to. A sibling project `<id>_h3image` is made with
the same manifest and character photographs (and any frame the user uploaded), and the pipeline's own `sheet` and
`frames` stages run into it. Open `<id>_h3image/compare.html` afterwards: gpt-image-2 on the left, H3-Image on the right.

    python -m bench.h3_image_compare fs_9452520f fs_636ba18b                 # preview: what would be made
    python -m bench.h3_image_compare fs_9452520f fs_636ba18b --execute
    python -m bench.h3_image_compare fs_9452520f --execute --scene scene1_shot1   # a quick first look

Finished images are kept, so a failed or stopped run resumes where it stopped.

What was found (project fs_636ba18b, December 2026): start frames made from the style sheet are good. Frames that
edit the previous frame are not: each edit adds grain and the end frame (an edit of an edit) is covered in noise, at
2752x1536 and at 1536x864 alike. Prompts that make H3-Image behave are in `H3ImageClient.picture_tags`.
"""
from __future__ import annotations

import argparse
import base64
import html
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from bench import h3_three_frame_pipeline as h3

ROOT = Path(__file__).resolve().parents[1]
FS_ROOT = Path(os.environ.get("ATLAS_FRAME_SLICE_ROOT", ROOT / "_storage/h3_three_frame_runs")).resolve()
MODELS = Path(os.environ.get("H3_IMAGE_MODELS", "/srv/models/minimax"))
DEFAULT_SD_CLI = Path("/srv/sd-cpp-build/bin/sd-cli")
DEFAULT_DIFFUSION = MODELS / "image" / "minimax_h3_image_pruned-Q8_0.gguf"
DEFAULT_VAE = MODELS / "image" / "vae" / "minimax_h3_image_vae_fp16.safetensors"
DEFAULT_LLM = MODELS / "gguf" / "qwen3vl_32b_minimax_h3-Q4_K_M.gguf"
# The model card says H3-Image is best from about 4 MP (2752x1536), but there an edit (middle/end frame) comes out
# covered in noise (tested); at 1536x864 it is clean, and that is the size of the gpt-image-2 frames.
DEFAULT_SIZE = "1536x864"
SUFFIX = "_h3image"


class H3ImageClient:
    """The two calls the pipeline makes on its image client (`images.generate` / `images.edit`), answered by
    one sd-cli run each. `image=` arrives as open file handles, in the order the prompt numbers them."""

    def __init__(self, sd_cli: Path, diffusion: Path, vae: Path, llm: Path, seed: int, gpu: str | None):
        self.cmd = [str(sd_cli), "--diffusion-model", str(diffusion), "--vae", str(vae), "--llm", str(llm),
                    "--cfg-scale", "1", "--sampling-method", "euler", "--sigmas", "minimax-h3-image",
                    "--diffusion-fa", "--rng", "cpu", "--seed", str(seed)]
        self.env = {**os.environ, **({"CUDA_VISIBLE_DEVICES": gpu} if gpu is not None else {})}
        self.images = self

    # H3-Image edits its first reference, so the pipeline's wording ("<Picture 1> is a reference page, use its
    # designs, ...") makes it return the page itself, and so does the long style paragraph. Sent as "style guide
    # only + the scene" it draws the scene in the sheet's style.
    SHEET_START_MARKER = "is the project's style and asset reference page"   # a start frame, not the sheet itself
    PEOPLE_MARKER = "is a real photograph of"
    EDIT_MARKER = "and the edit target"
    EDIT_KEEP = ("Keep everything else exactly the same: the same character design, line weight, palette, "
                 "background and composition.")

    @classmethod
    def picture_tags(cls, prompt: str) -> str:
        """The pipeline numbers references 'Image 1'; H3 reads them as '<Picture 1>'. A start frame made from the
        style sheet is sent as 'style guide only + the scene' (the sheet carries the style, so the style text is
        left out); a middle or end frame as one edit sentence. One with a person's photograph attached keeps the
        whole prompt: not tested."""
        tagged = re.sub(r"\bImage (\d+)\b", r"<Picture \1>", prompt)
        if cls.EDIT_MARKER in tagged:
            change = re.search(r"^Visible change: (.+)$", tagged, re.M)
            if change is None:
                raise ValueError("an edit prompt has no 'Visible change:' line to send H3-Image")
            return f"Edit <Picture 1>: {change.group(1).strip()} {cls.EDIT_KEEP}"
        if cls.SHEET_START_MARKER not in tagged or cls.PEOPLE_MARKER in tagged:
            return tagged
        scene = re.search(r"^Scene: (.+)$", tagged, re.M)
        if scene is None:
            raise ValueError("a start frame prompt has no 'Scene:' line to send H3-Image")
        return ("Use <Picture 1> only as a style guide. Draw a completely new scene: "
                f"{scene.group(1).strip()} Do not reproduce the page layout.")

    def generate(self, *, model: str, prompt: str, size: str, quality: str):
        return self._run(prompt, size, [])

    def edit(self, *, model: str, image: list, prompt: str, size: str, quality: str):
        return self._run(prompt, size, [f.name for f in image])

    def _run(self, prompt: str, size: str, references: list[str]):
        width, height = size.split("x")
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "out.png"
            cmd = [*self.cmd, "-p", self.picture_tags(prompt), "-W", width, "-H", height, "-o", str(target)]
            for ref in references:
                cmd += ["-r", ref]
            subprocess.run(cmd, env=self.env, check=True)
            data = base64.b64encode(target.read_bytes()).decode()
        return SimpleNamespace(data=[SimpleNamespace(b64_json=data)])


def prepare_project(project_id: str) -> tuple[Path, Path, dict]:
    """Make `<id>_h3image` beside the original: manifest, character photographs, user-uploaded frames."""
    source = FS_ROOT / project_id
    if not (source / "manifest.json").is_file():
        raise FileNotFoundError(f"no project {project_id} under {FS_ROOT} (set ATLAS_FRAME_SLICE_ROOT)")
    target = FS_ROOT / f"{project_id}{SUFFIX}"
    (target / "images").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / "manifest.json", target / "manifest.json")
    if (source / "characters").is_dir():
        shutil.copytree(source / "characters", target / "characters", dirs_exist_ok=True)
    data = h3.load_manifest(target / "manifest.json")
    for scene in data["scenes"]:
        for phase in h3.uploaded(scene):            # the user's own frames are not ours to regenerate
            original, copy = h3.frame_path(source, scene["id"], phase), h3.frame_path(target, scene["id"], phase)
            if original.is_file() and not copy.exists():
                shutil.copyfile(original, copy)
    return source, target, data


def write_comparison(source: Path, target: Path, data: dict) -> Path:
    """compare.html: for the sheet and every frame, gpt-image-2 left, H3-Image right."""
    rows = []
    items = ([("style sheet", h3.sheet_path(source), h3.sheet_path(target))] if "sheet" in data else [])
    for scene in data["scenes"]:
        for phase in h3.scene_frames(scene):
            items.append((f"{scene['id']} {phase}", h3.frame_path(source, scene["id"], phase),
                          h3.frame_path(target, scene["id"], phase)))

    def cell(path: Path) -> str:
        if not path.is_file():
            return "<div class=missing>not generated</div>"
        return f'<img src="{html.escape(os.path.relpath(path, target))}">'

    for label, old, new in items:
        rows.append(f"<h3>{html.escape(label)}</h3><div class=row><figure>{cell(old)}<figcaption>gpt-image-2"
                    f"</figcaption></figure><figure>{cell(new)}<figcaption>MiniMax H3-Image</figcaption></figure></div>")
    page = ("<!doctype html><meta charset=utf-8><title>gpt-image-2 vs H3-Image</title><style>"
            "body{font:14px sans-serif;margin:24px;background:#111;color:#eee}.row{display:flex;gap:12px}"
            "figure{flex:1;margin:0}img{width:100%}figcaption{opacity:.7;padding:4px 0}.missing{padding:40px;"
            "background:#222;text-align:center}</style>" + "".join(rows))
    out = target / "compare.html"
    out.write_text(page, encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("projects", nargs="+", help="project ids, e.g. fs_9452520f")
    ap.add_argument("--execute", action="store_true", help="run H3-Image (without it, only list what would be made)")
    ap.add_argument("--scene", action="append", default=[], help="only this scene id; repeatable")
    ap.add_argument("--size", default=DEFAULT_SIZE, help="WxH (default 16:9, about 4 MP)")
    ap.add_argument("--seed", type=int, default=900)
    ap.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES for sd-cli (GPU 0 was empty; GPU 1 is shared)")
    ap.add_argument("--sd-cli", type=Path, default=DEFAULT_SD_CLI)
    ap.add_argument("--diffusion-model", type=Path, default=DEFAULT_DIFFUSION)
    ap.add_argument("--vae", type=Path, default=DEFAULT_VAE)
    ap.add_argument("--llm", type=Path, default=DEFAULT_LLM)
    a = ap.parse_args(argv)
    try:
        if a.execute:
            missing = [p for p in (a.sd_cli, a.diffusion_model, a.vae, a.llm) if not p.is_file()]
            if missing:
                raise FileNotFoundError("missing: " + ", ".join(str(p) for p in missing))
        client = H3ImageClient(a.sd_cli, a.diffusion_model, a.vae, a.llm, a.seed, a.gpu)
        # One image at a time: each sd-cli run loads the model onto the GPU.
        args = SimpleNamespace(execute=a.execute, style_reference=None, workers=1,
                               image_model="minimax-h3-image", image_size=a.size, image_quality="n/a")
        for project_id in a.projects:
            source, target, data = prepare_project(project_id)
            scenes = h3.selected_scenes(data, a.scene)
            print(f"== {project_id} -> {target}")
            if "sheet" in data:
                h3.generate_sheet(args, data, target, client)
            h3.generate_frames(args, data, scenes, target, client)
            if a.execute:
                print(f"Compare: {write_comparison(source, target, data)}")
        return 0
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
