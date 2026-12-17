"""The Engine: what the H3 image model can do for one caller, synchronously.

`enhance` rewrites a prompt with the prompt-writer LLM, `render` draws one image. Both run on ComfyUI and share one
GPU lock: the enhancer unloads the image models before it loads its LLM, which must never happen under a render that
is running. The Studio (jobs, pages) and the frame-slice pipeline (one edit per frame) are both built on it.
"""
from __future__ import annotations

import io
import secrets
import threading
import time

from PIL import Image, ImageOps

from . import config, enhancer, sizes, workflows
from .comfy import ComfyClient, ComfyError


class RequestError(ValueError):
    """The request itself is wrong (400), as opposed to ComfyUI failing."""


def decode(data: bytes, index: int) -> Image.Image:
    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
        return image.convert("RGB")
    except Exception as error:
        raise RequestError(f"picture {index} is not a readable image ({error})") from error


def png(image: Image.Image) -> bytes:
    out = io.BytesIO()
    image.save(out, "PNG", compress_level=1)
    return out.getvalue()


def _vision_copy(image: Image.Image) -> Image.Image:
    scale = min(1.0, (config.VISION_PIXELS / (image.width * image.height)) ** 0.5)
    if scale >= 1.0:
        return image
    return image.resize((max(32, round(image.width * scale)), max(32, round(image.height * scale))), Image.LANCZOS)


def check_mode(mode: str, prompt: str, uploaded: int, style: str = enhancer.OFFICIAL) -> tuple[str, str]:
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


def check_settings(megapixels: float, steps: int, cfg: float) -> None:
    if megapixels not in sizes.MEGAPIXELS:
        raise RequestError(f"megapixels must be one of {sizes.MEGAPIXELS}")
    if not 1 <= steps <= 100:
        raise RequestError("steps must be between 1 and 100")
    if not 0 <= cfg <= 20:
        raise RequestError("cfg must be between 0 and 20")


class Engine:
    def __init__(self, comfy: ComfyClient):
        self.comfy = comfy
        self.gpu = threading.RLock()      # re-entrant: the Studio holds it to show a job as queued while it waits

    def enhance(self, mode: str, prompt: str, style: str, pictures: list[bytes]) -> dict:
        """The user's prompt rewritten by the prompt-writer LLM. Raises RequestError / ComfyError, never falls back
        silently: a failed enhancement must be visible, the caller keeps its own prompt."""
        mode, prompt = check_mode(mode, prompt, len(pictures), style)
        used = [decode(d, i) for i, d in enumerate(pictures[:enhancer.pictures_to_use(mode, prompt, len(pictures))], 1)]
        text = enhancer.fill_template(enhancer.task_template(mode, style), prompt)
        started = time.time()
        with self.gpu:
            names = [self.comfy.upload_image(png(_vision_copy(im)), f"enhance{i}.png") for i, im in enumerate(used, 1)]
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

    def render(self, *, mode: str, prompt: str, width: int, height: int, seed: int, steps: int, cfg: float,
               pictures: list[Image.Image], on_picture=None) -> bytes:
        """One image as PNG bytes. `on_picture(index, png_bytes)` sees each picture as it is uploaded."""
        with self.gpu:
            names = []
            for i, image in enumerate(pictures, 1):
                data = png(image)
                if on_picture:
                    on_picture(i, data)
                names.append(self.comfy.upload_image(data, f"picture{i}.png"))
            graph, out = workflows.generate_graph(mode=mode, prompt=prompt, width=width, height=height, seed=seed,
                                                  steps=steps, cfg=cfg, pictures=names)
            entry = self.comfy.wait(self.comfy.queue(graph))
            shot = entry["outputs"][out]["images"][0]
            return self.comfy.view(shot["filename"], shot.get("subfolder", ""), shot["type"])

    def edit_prompt(self, picture: bytes, instruction: str) -> str:
        """The prompt MiniMax is given for an edit: the prompt writer looks at `picture` and rewrites `instruction`
        (every character, object and background tagged). Show it, let the user change it, then pass it to `edit`."""
        mode, instruction = check_mode(enhancer.EDIT, instruction, 1)
        return self.enhance(mode, instruction, enhancer.OFFICIAL, [picture])["prompt"]

    def edit(self, picture: bytes, prompt: str, *, megapixels: float = 1, seed: int | None = None,
             steps: int = config.DEFAULT_STEPS, cfg: float = config.DEFAULT_CFG) -> bytes:
        """`picture` edited with exactly `prompt`, at its own shape scaled to `megapixels`."""
        mode, prompt = check_mode(enhancer.EDIT, prompt, 1)
        check_settings(megapixels, steps, cfg)
        image = decode(picture, 1)
        width, height = sizes.fit_size(image.width, image.height, megapixels)
        return self.render(mode=mode, prompt=prompt, width=width, height=height, steps=steps, cfg=cfg,
                           seed=secrets.randbelow(2 ** 32) if seed is None else seed,
                           pictures=[image.resize((width, height), Image.LANCZOS)])
