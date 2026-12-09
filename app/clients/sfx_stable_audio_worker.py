"""
Worker for sfx_stable_audio_client.py: run as `python sfx_stable_audio_worker.py request.json`.

Loads Stable Audio Open once and writes one WAV per job. It needs torch, diffusers and soundfile, so it runs under
the Python the client names, never inside the Atlas app. It imports nothing from Atlas.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main(request_path: str) -> int:
    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    import soundfile
    import torch
    from diffusers import StableAudioPipeline

    if not torch.cuda.is_available():
        print("no CUDA GPU is visible to this process; Stable Audio Open runs on the GPU", file=sys.stderr)
        return 2
    pipe = StableAudioPipeline.from_pretrained(request["model"], torch_dtype=torch.float16).to("cuda")
    for job in request["jobs"]:
        audio = pipe(job["prompt"], negative_prompt=request["negative"], num_inference_steps=request["steps"],
                     guidance_scale=request["cfg"], audio_end_in_s=job["seconds"], num_waveforms_per_prompt=1,
                     generator=torch.Generator("cpu").manual_seed(job["seed"])).audios[0]
        Path(job["out"]).parent.mkdir(parents=True, exist_ok=True)
        soundfile.write(job["out"], audio.T.float().cpu().numpy(), pipe.vae.sampling_rate)
        print(f"wrote {job['out']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
