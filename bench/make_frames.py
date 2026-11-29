"""
bench/make_frames.py

Make start / end frames for bench/h3_model_compare.py with gpt-image-2, standalone from
the Studio and PDF-review pipelines. It uses the same OpenAI image client they use:
no reference images -> a fresh image; one or more `--ref` images -> an edit that is
conditioned on all of them, so you can fix, restyle or regenerate an existing frame.

Needs OPENAI_API_KEY (from .env). Run from the repo root:

  # a fresh start frame
  python bench/make_frames.py --name hard_1_start --prompt-file prompts/hard_1_start.txt

  # an end frame that keeps the same person and room: pass the start frame as a reference
  python bench/make_frames.py --name hard_1_end --ref _storage/h3/model_compare/inputs/hard_1_start_v1.png \\
      --prompt "Same person and room. She has stepped to the right and holds the tablet up, smiling."

  # edit a frame you like (use it as the reference) or try three candidates
  python bench/make_frames.py --name hard_1_start --ref .../hard_1_start_v2.png --prompt "Make the lighting warmer"
  python bench/make_frames.py --name hard_1_end --prompt-file p.txt --count 3

Output (default _storage/h3/model_compare/inputs/):
  <name>_v1.png, <name>_v2.png, ...   a new version every run, so nothing is overwritten
  <name>_v1.txt                       the prompt, references and settings that made it
Point "first_frame" / "end_frame" in the compare config at the version you pick.

Keep --aspect the same as the case's "aspect_ratio" and use the same aspect for both
frames. Quality "high" costs more than "medium" (gpt-image-2 is billed per token).
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from PIL import Image

from app.pipeline.image_gen import SIZE_BY_ASPECT, OpenAIImageClient

DEFAULT_OUT = Path("_storage/h3/model_compare/inputs")


def _png_bytes(path: Path) -> bytes:
    """The client labels every reference image/png, so send real PNG data."""
    with Image.open(path) as im:
        buf = io.BytesIO()
        im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB").save(buf, format="PNG")
    return buf.getvalue()


def _next_version(out_dir: Path, name: str) -> int:
    taken = [int(p.stem.rsplit("_v", 1)[1]) for p in out_dir.glob(f"{name}_v*.png")
             if p.stem.rsplit("_v", 1)[1].isdigit()]
    return max(taken, default=0) + 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate or edit a frame with gpt-image-2")
    ap.add_argument("--name", required=True, help="output base name, e.g. hard_1_start")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--prompt", help="the image prompt")
    src.add_argument("--prompt-file", type=Path, help="read the prompt from a text file")
    ap.add_argument("--ref", action="append", default=[], type=Path,
                    help="reference image to edit or keep consistent with (repeatable)")
    ap.add_argument("--aspect", default="16:9", choices=sorted(SIZE_BY_ASPECT))
    ap.add_argument("--quality", choices=["low", "medium", "high"],
                    help="default: ATLAS_IMAGE_QUALITY or medium")
    ap.add_argument("--count", type=int, default=1, help="how many candidates to make")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding="utf-8")
    prompt = prompt.strip()
    if not prompt:
        sys.exit("the prompt is empty")
    if not 1 <= args.count <= 8:
        sys.exit("--count must be 1-8")
    for ref in args.ref:
        if not ref.is_file():
            sys.exit(f"reference image not found: {ref}")

    from app.config import make_openai_client
    try:
        client = OpenAIImageClient(make_openai_client(), aspect_ratio=args.aspect,
                                   quality=args.quality)
    except RuntimeError as e:
        sys.exit(str(e))

    refs = [_png_bytes(p) for p in args.ref]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    mode = f"edit of {len(refs)} reference(s)" if refs else "new image"
    print(f"{client.model} | {mode} | {client.size} | quality {client.quality}")

    for _ in range(args.count):
        try:
            image = client.generate(prompt, refs)
        except Exception as e:                   # openai errors: auth, content policy, rate limit
            print(f"generation failed: {e}", file=sys.stderr)
            return 1
        n = _next_version(args.out_dir, args.name)
        out = args.out_dir / f"{args.name}_v{n}.png"
        out.write_bytes(image)
        out.with_suffix(".txt").write_text(
            f"model: {client.model}\nsize: {client.size}\nquality: {client.quality}\n"
            f"references: {[str(p) for p in args.ref]}\n\nprompt:\n{prompt}\n", encoding="utf-8")
        print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
