"""Downloads the MiniMax-H3-Image models into ComfyUI/models (run on the GPU box).

    ~/venvs/hf/bin/python ~/atlas/h3_image_studio/scripts/download_models.py            # everything
    ~/venvs/hf/bin/python ~/atlas/h3_image_studio/scripts/download_models.py --skip enhancer

Files already complete are skipped (huggingface_hub resumes partial ones). The list is the one in the
"Models (ComfyUI/models)" note of SatoDive's H3 Image Studio workflow.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

COMFY = Path(os.environ.get("COMFY_DIR", Path.home() / "ComfyUI"))

# key -> (repo, path inside the repo, ComfyUI/models subfolder)
MODELS = {
    "diffusion": ("Comfy-Org/MiniMax-H3-Image", "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors",
                  "diffusion_models"),
    "text_encoder": ("Comfy-Org/MiniMax-H3", "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                     "text_encoders"),
    "vae": ("Comfy-Org/MiniMax-H3-Image", "vae/minimax_h3_image_vae_fp16.safetensors", "vae"),
    "lora": ("akatz-ai/MiniMax-H3-Image-Character-Swap-LoRA", "h3_image_character_swap_v1.safetensors", "loras"),
    "enhancer": ("Comfy-Org/Qwen3.5", "text_encoders/qwen3.5_9b_w4a8_gptq.safetensors", "text_encoders"),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", nargs="*", default=[], choices=list(MODELS), help="models not to download")
    args = ap.parse_args()
    if not (COMFY / "models").is_dir():
        sys.exit(f"{COMFY}/models not found - run setup_comfyui.sh first")
    for key, (repo, path, folder) in MODELS.items():
        if key in args.skip:
            continue
        dest = COMFY / "models" / folder / Path(path).name
        if dest.exists():
            print(f"[{key}] already there: {dest}", flush=True)
            continue
        print(f"[{key}] {repo}/{path}", flush=True)
        # download into the ComfyUI folder itself (no copy through the HF cache = no second 21 GB on disk)
        got = hf_hub_download(repo, path, local_dir=COMFY / "models" / folder / ".hf_tmp")
        shutil.move(got, dest)
        shutil.rmtree(COMFY / "models" / folder / ".hf_tmp", ignore_errors=True)
        print(f"[{key}] done: {dest} ({dest.stat().st_size / 1e9:.2f} GB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
