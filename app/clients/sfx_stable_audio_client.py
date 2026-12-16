"""
app/clients/sfx_stable_audio_client.py

Sound effects from text with Stable Audio Open 1.0, run on this machine's GPU.

The model needs torch and diffusers, which the Atlas environment does not have, so each batch of effects runs in
a worker process (sfx_stable_audio_worker.py) under the Python named by STABLE_AUDIO_OPEN_PYTHON. The worker loads
the model once, writes one WAV per effect and exits. Pin the GPU with CUDA_VISIBLE_DEVICES as for any other job.

    STABLE_AUDIO_OPEN_DIR     the model folder (diffusers layout), default /srv/models/stable-audio-open
    STABLE_AUDIO_OPEN_PYTHON  a Python with torch, diffusers and soundfile, default this process's Python

Licence: Stability AI Community License (free below US$1M yearly revenue; a larger business needs Stability's).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_MODEL_DIR = Path("/srv/models/stable-audio-open")
SFX_STEPS = 50                    # 50 and 100 steps sound the same; 50 takes half the time
SFX_CFG = 7.0
SFX_NEGATIVE_PROMPT = "low quality, noise, music, speech"
SFX_MAX_SECONDS = 47.0            # the model's window
WORKER = Path(__file__).with_name("sfx_stable_audio_worker.py")
WORKER_TIMEOUT_S = 30 * 60


class SfxError(RuntimeError):
    pass


def model_dir() -> Path:
    return Path(os.environ.get("STABLE_AUDIO_OPEN_DIR") or DEFAULT_MODEL_DIR)


def model_ready() -> bool:
    """The diffusers folder is on this machine and readable by this user (its index and the transformer weights are
    there). os.access answers False for a missing or unreadable path instead of raising, which a shared model folder
    this user cannot enter would otherwise do on every request."""
    folder = model_dir()
    return all(os.access(path, os.R_OK) for path in
               (folder / "model_index.json", folder / "transformer" / "diffusion_pytorch_model.safetensors"))


def worker_python() -> str:
    return os.environ.get("STABLE_AUDIO_OPEN_PYTHON") or sys.executable


class StableAudioSfxClient:
    """Generates sound effects as WAV files (44.1 kHz stereo)."""

    def __init__(self, steps: int = SFX_STEPS):
        if not model_ready():
            raise SfxError(f"Stable Audio Open is not installed at {model_dir()} (set STABLE_AUDIO_OPEN_DIR)")
        self.steps = steps

    def generate(self, jobs: list[tuple[str, Path, int, float]]) -> None:
        """Write one effect per job: (prompt, target wav path, seed, seconds long)."""
        if not jobs:
            return
        for _, _, _, seconds in jobs:
            if not 0 < seconds <= SFX_MAX_SECONDS:
                raise SfxError(f"an effect is at most {SFX_MAX_SECONDS:g} s long, not {seconds:g}")
        with tempfile.TemporaryDirectory() as tmp:
            request = Path(tmp) / "request.json"
            request.write_text(json.dumps({
                "model": str(model_dir()), "steps": self.steps, "cfg": SFX_CFG, "negative": SFX_NEGATIVE_PROMPT,
                "jobs": [{"prompt": prompt, "out": str(out), "seed": seed, "seconds": seconds}
                         for prompt, out, seed, seconds in jobs]}),
                encoding="utf-8")
            try:
                proc = subprocess.run([worker_python(), str(WORKER), str(request)], capture_output=True, text=True,
                                      timeout=WORKER_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                raise SfxError(f"sound effects timed out after {WORKER_TIMEOUT_S // 60} min")
        if proc.returncode != 0:
            raise SfxError((proc.stderr or proc.stdout).strip()[-800:] or "the sound effect worker failed")
        missing = [str(out) for _, out, _, _ in jobs if not Path(out).is_file()]
        if missing:
            raise SfxError(f"the worker finished without writing {missing[0]}")
