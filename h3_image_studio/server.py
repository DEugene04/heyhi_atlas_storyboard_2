"""HTTP API + the page of the H3 Image Studio.  Run:  python -m h3_image_studio"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from . import config, enhancer, sizes
from .comfy import ComfyClient, ComfyError
from .studio import RequestError, Studio

STATIC = Path(__file__).parent / "static"

app = FastAPI(title="H3 Image Studio")
comfy = ComfyClient(config.COMFY_URL)
studio = Studio(comfy)

_MODELS = [("diffusion_models", config.UNET), ("text_encoders", config.TEXT_ENCODER), ("vae", config.VAE),
           ("loras", config.SWAP_LORA), ("text_encoders", config.ENHANCER_LLM)]


def _fail(error: Exception) -> HTTPException:
    return HTTPException(400 if isinstance(error, RequestError) else 502, str(error))


@app.get("/")
def page() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/options")
def options() -> dict:
    return {"modes": enhancer.MODES, "styles": enhancer.STYLES, "aspect_ratios": list(sizes.RATIOS),
            "megapixels": sizes.MEGAPIXELS, "steps": config.DEFAULT_STEPS, "cfg": config.DEFAULT_CFG,
            "sampler": config.SAMPLER, "scheduler": config.SCHEDULER, "max_pictures": config.MAX_PICTURES}


@app.get("/api/status")
def status() -> dict:
    """Is ComfyUI up, and are the model files where it looks for them?"""
    if not comfy.is_up():
        return {"comfy_up": False, "missing_models": []}
    missing = [f"{folder}/{name}" for folder, name in _MODELS if name not in comfy.model_files(folder)]
    return {"comfy_up": True, "missing_models": missing}


@app.post("/api/enhance")
def enhance(mode: str = Form(...), prompt: str = Form(...), style: str = Form(enhancer.DETAILED),
            pictures: list[UploadFile] = File(default=[])) -> dict:
    try:
        return studio.enhance(mode, prompt, style, [p.file.read() for p in pictures])
    except (RequestError, ComfyError) as error:
        raise _fail(error)


@app.post("/api/generate")
def generate(mode: str = Form(...), prompt: str = Form(...), aspect_ratio: str = Form("1:1"),
             megapixels: float = Form(1), steps: int = Form(config.DEFAULT_STEPS), cfg: float = Form(config.DEFAULT_CFG),
             seed: str = Form(""), pictures: list[UploadFile] = File(default=[])) -> dict:
    try:
        return studio.start(mode=mode, prompt=prompt, aspect_ratio=aspect_ratio, megapixels=megapixels, steps=steps,
                            cfg=cfg, seed=int(seed) if seed.strip() else None,
                            pictures=[p.file.read() for p in pictures])
    except (RequestError, ComfyError) as error:
        raise _fail(error)
    except ValueError as error:           # a seed that is not a number
        raise HTTPException(400, f"seed must be a whole number ({error})")


@app.get("/api/jobs/{job_id}")
def job(job_id: str) -> dict:
    found = studio.job(job_id)
    if not found:
        raise HTTPException(404, "no such job")
    return found


@app.get("/api/jobs/{job_id}/image")
def image(job_id: str, size: str = "preview") -> FileResponse:
    path = studio.image_path(job_id, preview=size != "full")
    if not path or not path.is_file():
        raise HTTPException(404, "no image for this job (yet)")
    return FileResponse(path, filename=f"{job_id}.png" if size == "full" else None)
