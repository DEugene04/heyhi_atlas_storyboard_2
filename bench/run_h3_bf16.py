"""Run the BF16 AdaLN-pruned MiniMax-H3 Ref2VA model on the GPU server.

Copy this file to /home/daffa/projects/minimax-h3/run_h3.py on the server.
Edit the configuration below, then use --check, preview, and finally --run.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys


PROJECT = Path("/home/daffa/projects/minimax-h3")
MODEL_DIR = Path("/srv/models/minimax/gguf")
SD_CLI = PROJECT / "tools/stable-diffusion.cpp/build/bin/sd-cli"
BF16_REF2VA = PROJECT / "models/bf16/minimax_h3_ref2va_pruned_bf16.safetensors"

# Edit these values. All paths must be paths ON THE GPU SERVER.
PROMPT = ""  # Describe the scene; refer to the first image as <Picture 1>.
IMAGE_PATHS: list[str] = []  # e.g. ["/home/daffa/projects/minimax-h3/inputs/character.png"]
AUDIO_PATHS: list[str] = []  # WAV or MP3, e.g. ["/home/daffa/projects/minimax-h3/inputs/voice.mp3"]
DURATION_SECONDS = 5.0  # H3's output limit is 15 seconds; 24 fps grid caps at 14.375 s.
WIDTH = 864
HEIGHT = 480
STEPS = 20
SEED = 42
OUTPUT_PATH = PROJECT / "outputs/h3_ref2va.webm"

# Two 48 GB cards are present, but VRAM is separate. The runtime can place
# model weights across them automatically. Set to "0" to reserve GPU 1.
VISIBLE_GPUS = "0,1"

MODEL_FILES = {
    "video VAE": MODEL_DIR / "vae/minimax_h3_video_vae_fp16.safetensors",
    "audio VAE": MODEL_DIR / "vae/minimax_h3_audio_vae_fp32.safetensors",
    "text encoder": MODEL_DIR / "qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="Check the runtime and model files only")
    p.add_argument("--run", action="store_true", help="Actually run GPU inference")
    p.add_argument("--mode", choices=("ref2va", "fl2va"), default="ref2va")
    p.add_argument("--diffusion-model", type=Path, default=BF16_REF2VA)
    p.add_argument("--backend", default="diffusion=cuda0,te=cuda1,vae=cuda1")
    p.add_argument("--params-backend", help="Optional parameter storage, such as diffusion=disk")
    p.add_argument("--split-mode", help="Optional multi-GPU layer or row split")
    p.add_argument("--max-vram", default="cuda0=45,cuda1=22.8")
    p.add_argument("--image", action="append", default=[], help="Additional reference image path")
    p.add_argument("--audio", action="append", default=[], help="Additional reference audio WAV path")
    p.add_argument("--first-frame", type=Path, help="FL2VA initial frame")
    p.add_argument("--last-frame", type=Path, help="FL2VA final frame")
    p.add_argument("--prompt-file", type=Path, help="Read prompt from a UTF-8 text file")
    p.add_argument("--seconds", type=float, default=DURATION_SECONDS)
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--width", type=int, default=WIDTH)
    p.add_argument("--height", type=int, default=HEIGHT)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--lora", type=Path, help="Optional compatible MiniMax-H3 turbo LoRA")
    p.add_argument("--lora-apply-mode", choices=("auto", "immediately", "at_runtime"), default="at_runtime")
    p.add_argument("--output", type=Path, default=OUTPUT_PATH)
    return p


def video_frames(seconds: float) -> int:
    if not math.isfinite(seconds) or seconds < 4 or seconds > 15:
        raise ValueError("--seconds must be between 4 and 15 for MiniMax-H3")
    # H3 aligns frames to 17k+5. Select the nearest valid frame count.
    frames = 5 + 17 * max(0, round((seconds * 24 - 5) / 17))
    return min(max(frames, 107), 345)  # Aligned frame counts within 4-15 seconds.


def require_file(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"{label} does not exist: {path}")
    return path


def wav_audio(path: Path) -> Path:
    if path.suffix.lower() == ".wav":
        return path
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise ValueError("MP3 conversion requires the project's .venv Python") from exc
    fingerprint = f"{path}:{path.stat().st_mtime_ns}:{path.stat().st_size}"
    short_hash = hashlib.sha256(fingerprint.encode()).hexdigest()[:10]
    converted = PROJECT / "inputs/converted" / f"{path.stem}-{short_hash}.wav"
    if not converted.is_file():
        converted.parent.mkdir(parents=True, exist_ok=True)
        print(f"Converting reference audio to WAV: {path} -> {converted}")
        subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(path),
             "-ac", "2", "-ar", "32000", "-c:a", "pcm_s16le", str(converted)],
            check=True,
        )
    return converted


def main() -> int:
    args = parser().parse_args()
    try:
        cli = require_file(SD_CLI, "sd-cli")
        models = {name: require_file(path, name) for name, path in MODEL_FILES.items()}
        diffusion_model = require_file(args.diffusion_model, "diffusion model")
        print("Runtime and model files found.")
        if args.check:
            return 0

        prompt = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else PROMPT
        if not prompt.strip():
            raise ValueError("PROMPT is empty")
        images = [require_file(Path(path), "reference image") for path in [*IMAGE_PATHS, *args.image]]
        audios = [wav_audio(require_file(Path(path), "reference audio"))
                  for path in [*AUDIO_PATHS, *args.audio]]
        if args.mode == "ref2va":
            if args.first_frame or args.last_frame:
                raise ValueError("FL2VA frame arguments cannot be used with Ref2VA")
            if not images and not audios:
                raise ValueError("Add IMAGE_PATHS or AUDIO_PATHS, or pass --image/--audio")
        else:
            if images or audios:
                raise ValueError("FL2VA accepts first/last images, not reference images/audio")
            if not args.first_frame and not args.last_frame:
                raise ValueError("FL2VA needs --first-frame and/or --last-frame")
            first_frame = (require_file(args.first_frame, "first frame")
                           if args.first_frame else None)
            last_frame = (require_file(args.last_frame, "last frame")
                          if args.last_frame else None)
        for path in images:
            if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                raise ValueError(f"Unsupported reference image extension: {path}")
        if args.width <= 0 or args.height <= 0 or args.width % 32 or args.height % 32:
            raise ValueError("width and height must be positive multiples of 32")
        if args.steps < 1:
            raise ValueError("--steps must be positive")

        frames = video_frames(args.seconds)
        output = args.output.expanduser().resolve()
        if output.suffix.lower() != ".webm":
            raise ValueError("OUTPUT_PATH must end in .webm")
        if output.exists():
            raise ValueError(f"Output already exists; choose a new --output path: {output}")
        if args.lora:
            lora = require_file(args.lora, "turbo LoRA")
            prompt = f"{prompt.strip()}<lora:{lora.stem}:1>"
        command = [
            str(cli), "-M", "vid_gen",
            "--diffusion-model", str(diffusion_model),
            "--vae", str(models["video VAE"]),
            "--audio-vae", str(models["audio VAE"]),
            "--llm", str(models["text encoder"]),
            "-p", prompt.strip(),
        ]
        if args.lora:
            command += ["--lora-model-dir", str(lora.parent)]
            command += ["--lora-apply-mode", args.lora_apply_mode]
        for path in images:
            command += ["--ref-image", str(path)]
        for path in audios:
            command += ["--ref-audio", str(path)]
        if args.mode == "fl2va":
            if first_frame:
                command += ["--init-img", str(first_frame)]
            if last_frame:
                command += ["--end-img", str(last_frame)]
        command += [
            "--cfg-scale", "1.0",
            "--backend", args.backend,
            "--max-vram", args.max_vram,
            "-W", str(args.width), "-H", str(args.height),
            "--fps", "24", "--video-frames", str(frames),
            "--steps", str(args.steps), "-s", str(args.seed),
            "--rng", "cpu", "-o", str(output), "-v",
        ]
        if args.params_backend:
            command += ["--params-backend", args.params_backend]
        if args.split_mode:
            command += ["--split-mode", args.split_mode]
        print(f"Output duration: {frames / 24:.3f} seconds ({frames} frames)")
        print(f"Visible GPUs: {VISIBLE_GPUS}")
        print("Command:", shlex.join(command))
        if not args.run:
            print("Preview only. Add --run to start GPU inference.")
            return 0
        output.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = VISIBLE_GPUS
        return subprocess.call(command, env=env)
    except (OSError, UnicodeError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
