"""The Studio: validates a request, prepares pictures, runs the ComfyUI graphs and keeps the results on disk.

One GPU job at a time (the Engine's lock).
"""
from __future__ import annotations

import io
import json
import secrets
import threading
import time
import traceback
import uuid
from pathlib import Path

from PIL import Image

from . import config, enhancer, sizes
from .comfy import ComfyClient, ComfyError
from .engine import Engine, RequestError, check_mode, decode

PREVIEW_SIDE = 2048                   # what the page shows; the full-size PNG is a download


class Studio:
    def __init__(self, comfy: ComfyClient, storage: Path = config.STORAGE):
        self.engine = Engine(comfy)
        self.storage = storage
        self.storage.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ enhance
    def enhance(self, mode: str, prompt: str, style: str, pictures: list[bytes]) -> dict:
        return self.engine.enhance(mode, prompt, style, pictures)

    # ----------------------------------------------------------------- generate
    def start(self, *, mode: str, prompt: str, aspect_ratio: str, megapixels: float, steps: int, cfg: float,
              seed: int | None, pictures: list[bytes]) -> dict:
        """Validates, then renders in a background thread. Returns the job (poll it with `job`)."""
        mode, prompt = check_mode(mode, prompt, len(pictures))
        if megapixels not in sizes.MEGAPIXELS:
            raise RequestError(f"megapixels must be one of {sizes.MEGAPIXELS}")
        if not 1 <= steps <= 100:
            raise RequestError("steps must be between 1 and 100")
        if not 0 <= cfg <= 20:
            raise RequestError("cfg must be between 0 and 20")
        if mode == enhancer.TEXT_TO_IMAGE and aspect_ratio not in sizes.RATIOS:
            raise RequestError(f"aspect_ratio must be one of {list(sizes.RATIOS)}")
        decoded = [decode(d, i) for i, d in
                   enumerate(pictures[:enhancer.pictures_to_use(mode, prompt, len(pictures))], 1)]
        if mode == enhancer.TEXT_TO_IMAGE:
            width, height = sizes.ratio_size(aspect_ratio, megapixels)
        else:                              # edit / swap keep picture 1's shape, scaled to the megapixels
            width, height = sizes.fit_size(decoded[0].width, decoded[0].height, megapixels)
            decoded[0] = decoded[0].resize((width, height), Image.LANCZOS)
        job = {"id": time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6], "status": "queued", "mode": mode,
               "prompt": prompt, "aspect_ratio": aspect_ratio if mode == enhancer.TEXT_TO_IMAGE else "",
               "megapixels": megapixels, "steps": steps, "cfg": cfg,
               "seed": secrets.randbelow(2 ** 32) if seed is None else seed, "width": width, "height": height,
               "pictures": len(decoded), "created": time.time(), "seconds": None, "error": None}
        with self._lock:
            self._jobs[job["id"]] = job
        threading.Thread(target=self._run, args=(job, decoded), daemon=True).start()
        return dict(job)

    def _run(self, job: dict, pictures: list[Image.Image]) -> None:
        folder = self.storage / job["id"]
        try:
            with self.engine.gpu:         # a job waits as "queued" until the GPU is free
                job["status"] = "running"
                started = time.time()
                folder.mkdir(parents=True)
                result = self.engine.render(
                    mode=job["mode"], prompt=job["prompt"], width=job["width"], height=job["height"],
                    seed=job["seed"], steps=job["steps"], cfg=job["cfg"], pictures=pictures,
                    on_picture=lambda i, data: (folder / f"picture_{i}.png").write_bytes(data))
            (folder / "result.png").write_bytes(result)
            preview = Image.open(io.BytesIO(result)).convert("RGB")
            preview.thumbnail((PREVIEW_SIDE, PREVIEW_SIDE), Image.LANCZOS)
            preview.save(folder / "preview.webp", "WEBP", quality=88)
            job["seconds"] = round(time.time() - started, 1)
            job["status"] = "done"
        except Exception as error:
            job["status"], job["error"] = "error", str(error)
            if not isinstance(error, ComfyError):
                traceback.print_exc()
        finally:
            if folder.exists():
                (folder / "meta.json").write_text(json.dumps(job, indent=2))

    # ---------------------------------------------------------------- read back
    def job(self, job_id: str) -> dict | None:
        with self._lock:
            if job_id in self._jobs:
                return dict(self._jobs[job_id])
        if "/" in job_id or ".." in job_id:
            return None
        meta = self.storage / job_id / "meta.json"
        return json.loads(meta.read_text()) if meta.is_file() else None

    def image_path(self, job_id: str, preview: bool) -> Path | None:
        job = self.job(job_id)
        if not job or job["status"] != "done":
            return None
        return self.storage / job_id / ("preview.webp" if preview else "result.png")
