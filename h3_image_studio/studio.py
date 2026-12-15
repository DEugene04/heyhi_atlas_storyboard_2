"""The Studio: validates a request, prepares pictures, runs the ComfyUI graphs and keeps the results on disk.

One GPU job at a time (`_gpu`): the enhancer unloads the image models before it loads its LLM, which must never
happen under a render that is running.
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

from PIL import Image, ImageOps

from . import config, enhancer, sizes, workflows
from .comfy import ComfyClient, ComfyError

PREVIEW_SIDE = 2048                   # what the page shows; the full-size PNG is a download


class RequestError(ValueError):
    """The request itself is wrong (400), as opposed to ComfyUI failing."""


def _decode(data: bytes, index: int) -> Image.Image:
    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
        return image.convert("RGB")
    except Exception as error:
        raise RequestError(f"picture {index} is not a readable image ({error})") from error


def _png(image: Image.Image) -> bytes:
    out = io.BytesIO()
    image.save(out, "PNG", compress_level=1)
    return out.getvalue()


def _vision_copy(image: Image.Image) -> Image.Image:
    scale = min(1.0, (config.VISION_PIXELS / (image.width * image.height)) ** 0.5)
    if scale >= 1.0:
        return image
    return image.resize((max(32, round(image.width * scale)), max(32, round(image.height * scale))), Image.LANCZOS)


class Studio:
    def __init__(self, comfy: ComfyClient, storage: Path = config.STORAGE):
        self.comfy = comfy
        self.storage = storage
        self.storage.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._gpu = threading.Lock()

    # ------------------------------------------------------------------ enhance
    def enhance(self, mode: str, prompt: str, style: str, pictures: list[bytes]) -> dict:
        """The user's prompt rewritten by the prompt-writer LLM. Raises RequestError / ComfyError, never falls back
        silently: a failed enhancement must be visible, the page keeps the user's own prompt."""
        mode, prompt = self._check_mode(mode, prompt, len(pictures), style)
        used = [_decode(d, i) for i, d in enumerate(pictures[:enhancer.pictures_to_use(mode, prompt, len(pictures))], 1)]
        text = enhancer.fill_template(enhancer.task_template(mode, style), prompt)
        started = time.time()
        with self._gpu:
            names = [self.comfy.upload_image(_png(_vision_copy(im)), f"enhance{i}.png") for i, im in enumerate(used, 1)]
            graph, out = workflows.enhance_graph(system_prompt=enhancer.system_prompt(mode, style), prompt=text,
                                                 seed=secrets.randbelow(2 ** 32), pictures=names)
            self.comfy.free_memory()          # the LLM must not share VRAM with the 21 GB image model
            entry = self.comfy.wait(self.comfy.queue(graph))
            self.comfy.free_memory()          # and the image model reloads clean afterwards
        raw = "\n".join(entry["outputs"].get(out, {}).get("text", []))
        caption, ratio = enhancer.read_answer(raw, mode, style)
        if not caption:
            raise ComfyError("the prompt writer did not return a usable prompt; it answered: " + raw[:300])
        return {"prompt": caption, "aspect_ratio": ratio if ratio in sizes.RATIOS else "",
                "seconds": round(time.time() - started, 1)}

    # ----------------------------------------------------------------- generate
    def start(self, *, mode: str, prompt: str, aspect_ratio: str, megapixels: float, steps: int, cfg: float,
              seed: int | None, pictures: list[bytes]) -> dict:
        """Validates, then renders in a background thread. Returns the job (poll it with `job`)."""
        mode, prompt = self._check_mode(mode, prompt, len(pictures))
        if megapixels not in sizes.MEGAPIXELS:
            raise RequestError(f"megapixels must be one of {sizes.MEGAPIXELS}")
        if not 1 <= steps <= 100:
            raise RequestError("steps must be between 1 and 100")
        if not 0 <= cfg <= 20:
            raise RequestError("cfg must be between 0 and 20")
        if mode == enhancer.TEXT_TO_IMAGE and aspect_ratio not in sizes.RATIOS:
            raise RequestError(f"aspect_ratio must be one of {list(sizes.RATIOS)}")
        decoded = [_decode(d, i) for i, d in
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
            with self._gpu:
                job["status"] = "running"
                started = time.time()
                folder.mkdir(parents=True)
                names = []
                for i, image in enumerate(pictures, 1):
                    data = _png(image)
                    (folder / f"picture_{i}.png").write_bytes(data)
                    names.append(self.comfy.upload_image(data, f"picture{i}.png"))
                graph, out = workflows.generate_graph(
                    mode=job["mode"], prompt=job["prompt"], width=job["width"], height=job["height"], seed=job["seed"],
                    steps=job["steps"], cfg=job["cfg"], pictures=names)
                entry = self.comfy.wait(self.comfy.queue(graph))
                shot = entry["outputs"][out]["images"][0]
                png = self.comfy.view(shot["filename"], shot.get("subfolder", ""), shot["type"])
                (folder / "result.png").write_bytes(png)
                preview = Image.open(io.BytesIO(png)).convert("RGB")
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

    # ------------------------------------------------------------------ checks
    @staticmethod
    def _check_mode(mode: str, prompt: str, uploaded: int, style: str = enhancer.OFFICIAL) -> tuple[str, str]:
        if mode not in enhancer.MODES:
            raise RequestError(f"mode must be one of {enhancer.MODES}")
        if style not in enhancer.STYLES:
            raise RequestError(f"style must be one of {enhancer.STYLES}")
        prompt = (prompt or "").strip()
        if not prompt:
            raise RequestError("write a prompt first")
        need = enhancer.MIN_PICTURES[mode]
        if uploaded < need:
            raise RequestError(f"{mode.replace('_', ' ')} needs at least {need} picture{'s' if need > 1 else ''}"
                               + (" (picture 1 = the scene, picture 2 = the character)" if mode == enhancer.SWAP else ""))
        if uploaded > config.MAX_PICTURES:
            raise RequestError(f"at most {config.MAX_PICTURES} pictures")
        return mode, prompt
