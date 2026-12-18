"""
app/frame_slice.py — API + static UI for the three-frame ("frame slice") workflow.

The workflow itself lives in bench/h3_three_frame_pipeline.py and is not
reimplemented here: this module stores one project directory per storyboard,
runs the script's own stages (validate / frames / render / assemble) as
subprocesses and reports what is on disk. The script already refuses to spend
anything without --execute, so every paid stage here takes `execute` and
defaults to a free preview that returns the plan the script prints.

    GET  /frame-slice/                          the UI
    GET  /frame-slice/ui/{file}                 UI assets (allow-list)
    GET  /frame-slice/defaults                  example storyboard + what this machine can run
    POST /frame-slice/projects                  save a storyboard (validated by the script's loader)
    GET  /frame-slice/projects                  list projects
    GET  /frame-slice/projects/{id}             storyboard + per-scene frame/clip status
    POST /frame-slice/projects/{id}/sheet       stage 'sheet'    (optional style/asset reference page)
    POST /frame-slice/projects/{id}/frames      stage 'frames'   (OpenAI image API, paid with execute; frame_engine gpt_minimax draws the middle/end frames on MiniMax H3-Image in ComfyUI instead)
    POST /frame-slice/projects/{id}/render      stage 'render'   (MiniMax H3 FL2VA sd-server, with execute)
    POST /frame-slice/projects/{id}/voice       stage 'voice'    (ElevenLabs speech-to-speech on the speaking clips, with execute)
    GET  /frame-slice/voices                    the ElevenLabs voices to choose a character's voice from
    POST /frame-slice/projects/{id}/narrate     stage 'narrate'   (ElevenLabs text-to-speech: the narrator's lines, with execute)
    POST /frame-slice/projects/{id}/sfx         stage 'sfx'      (motion is measured in each rendered clip and a vision model decides the sound of each movement; Stable Audio Open makes them on this machine's GPU)
    POST /frame-slice/projects/{id}/assemble    stage 'assemble' (ffmpeg, character voices + optional narration + sound effects + music)
    GET  /frame-slice/files/{id}/{path}         generated PNG / WebM / MP4

As everywhere in the API: 409 wrong order or busy, 422 bad input, 503 this
machine is not set up for the stage (no key, no GPU runner, no ffmpeg).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Literal

import requests
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from app.clients import sfx_stable_audio_client
from app.paths import REPO_ROOT
from app.utils.io_utils import atomic_write_text
from app import costs
from bench import h3_three_frame_pipeline as h3
from h3_image_studio import config as h3_image_config
from h3_image_studio.comfy import ComfyClient

FS_ROOT = Path(
    os.environ.get("ATLAS_FRAME_SLICE_ROOT", "_storage/h3_three_frame_runs")
).resolve()
UI_ROOT = REPO_ROOT / "web" / "frame_slice"
EXAMPLE_MANIFEST = REPO_ROOT / "bench" / "examples" / "h3_three_frame_example.json"
SHEET_EXAMPLE_MANIFEST = REPO_ROOT / "bench" / "examples" / "h3_sheet_example.json"
VOX_EXAMPLE_MANIFEST = REPO_ROOT / "bench" / "examples" / "h3_vox_example.json"
VOX_PHISHING_EXAMPLE_MANIFEST = REPO_ROOT / "bench" / "examples" / "h3_vox_phishing_example.json"

_ID_RE = re.compile(r"^fs_[a-z0-9]{8}$")
_UI_ASSETS = {"styles.css": "text/css", "app.js": "text/javascript"}
_SERVABLE = {".png", ".webm", ".mp4", ".html", ".txt"}
_AUDIO_SUFFIXES = {".mp3", ".wav", ".m4a"}
MAX_AUDIO_BYTES = 100 * 1024 * 1024
# generous: the GPU stage is the slow one (two renders per scene, ~12 min each at 768P:
# a 15-shot storyboard is 6-10 h)
_TIMEOUT_S = {"sheet": 10 * 60, "frames": 30 * 60, "render": 14 * 3600, "voice": 30 * 60, "narrate": 30 * 60, "sfx": 30 * 60, "assemble": 15 * 60}

router = APIRouter(prefix="/frame-slice", tags=["Frame slice UI"])

_running: dict[str, str] = {}      # project_id -> stage in flight (this process)
_running_lock = threading.Lock()


# ------------------------------------------------------------------ helpers
def _project_dir(project_id: str, must_exist: bool = True) -> Path:
    if not _ID_RE.match(project_id):
        raise HTTPException(422, "invalid project id")
    d = FS_ROOT / project_id
    if must_exist and not (d / "manifest.json").is_file():
        raise HTTPException(404, f"unknown project '{project_id}'")
    return d


def _manifest(d: Path) -> dict:
    return h3.load_manifest(d / "manifest.json")


def _exists(p: Path) -> bool:
    return p.is_file() and p.stat().st_size > 0


def _sfx_plans(d: Path, scene: dict) -> dict:
    """For each rendered half: None until a vision model has watched the clip, then what it decided (the ambience, the
    time of each one-off and what it left out) and whether the effects file is made."""
    plans = {}
    for phase, _, _ in h3.scene_halves(scene):
        if not _exists(h3.clip_path(d, scene["id"], phase)):
            continue
        plan = h3.sfx_plan(d, scene["id"], phase)
        plans[phase] = None if plan is None else {
            "ambience": plan["ambience"], "effects": [{"at": e["at"], "sound": e["sound"]} for e in plan["effects"]],
            "dropped": plan["dropped"], "made": _exists(h3.sfx_path(d, scene["id"], phase))}
    return plans


def _status(project_id: str, d: Path) -> dict:
    data = _manifest(d)
    image_cost = costs.cost_by_asset(d, "L4")        # USD per image file, from the frames/sheet stages
    ai_cost = costs.cost_by_asset(d, "L2")           # USD per AI writing stage (script, style, frames, lines, outline)
    scenes = []
    for scene in data["scenes"]:
        sid = scene["id"]
        scenes.append({
            "id": sid,
            "shape": scene.get("shape"),
            "upload": h3.uploaded(scene),
            "frames": {p: _exists(h3.frame_path(d, sid, p)) for p in h3.scene_frames(scene)},
            "frame_cost_usd": {p: image_cost.get(h3.frame_path(d, sid, p).name) for p in h3.scene_frames(scene)},
            "clips": {p: _exists(h3.clip_path(d, sid, p)) for p, _, _ in h3.scene_halves(scene)},
            "voices": {p: _exists(h3.voice_path(d, sid, p)) for p in h3.speaking_halves(scene)},
            "narration": {p: _exists(h3.narration_path(d, sid, p)) for p in h3.narrated_halves(scene)},
            "sfx": _sfx_plans(d, scene),
        })
    stats = {f"{sub}/{f.name}": f.stat()                         # each picture/clip/video's last change (the page puts it in the
             for sub, pattern in (("images", "*.png"), ("clips", "*.webm"), ("final", "*.mp4"))   # file's URL, so a changed file is
             for f in (d / sub).glob(pattern)}                    # fetched again and an unchanged one never is) and its size
    return {
        "project_id": project_id,
        "mtimes": {rel: st.st_mtime_ns for rel, st in stats.items()},
        "file_bytes": {rel: st.st_size for rel, st in stats.items()},     # so the page can say what loading a scene's images costs
        "running": _running.get(project_id),
        "sheet": {"configured": "sheet" in data, "exists": _exists(h3.sheet_path(d)),
                  "cost_usd": image_cost.get(h3.sheet_path(d).name)},
        "image_cost_usd": round(sum(image_cost.values()), 6),
        "ai_cost_usd": round(sum(ai_cost.values()), 6),                 # the AI writing stages, by stage below
        "ai_cost_by_stage": ai_cost,
        "scenes": scenes,
        "frames_done": sum(all(s["frames"].values()) for s in scenes),
        "clips_done": sum(all(s["clips"].values()) for s in scenes),
        "voices_done": sum(v for s in scenes for v in s["voices"].values()),
        "voices_total": sum(len(s["voices"]) for s in scenes),
        "narration_done": sum(v for s in scenes for v in s["narration"].values()),
        "narration_total": sum(len(s["narration"]) for s in scenes),
        "sfx_total": sum(len(s["sfx"]) for s in scenes),                         # rendered clips: each can be watched
        "sfx_watched": sum(p is not None for s in scenes for p in s["sfx"].values()),
        "sfx_sounds": sum(len(p["effects"]) + bool(p["ambience"]) for s in scenes for p in s["sfx"].values() if p),
        "final": _exists(d / "final" / "video.mp4"),
        "has_voice": any((d / "inputs").glob("voice.*")),
        "has_music": any((d / "inputs").glob("music.*")),
    }


def _openai_key_configured() -> bool:
    if os.getenv("HEYHI_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY"):
        return True
    try:                       # the script also reads the repo-root .env
        from dotenv import dotenv_values
        env = dotenv_values(REPO_ROOT / ".env")
    except ImportError:
        return False
    return bool(env.get("HEYHI_OPENAI_API_KEY") or env.get("OPENAI_API_KEY"))


def _elevenlabs_key_configured() -> bool:
    if os.getenv("HEYHI_ELEVENLABS_API_KEY"):
        return True
    try:
        from dotenv import dotenv_values
        return bool(dotenv_values(REPO_ROOT / ".env").get("HEYHI_ELEVENLABS_API_KEY"))
    except ImportError:
        return False


def _h3_server_reachable() -> bool:
    """Any HTTP answer from the configured FL2VA sd-server counts as reachable."""
    url = h3.server_url_from_env()
    if not url:
        return False
    try:
        requests.get(url, timeout=2, proxies={"http": None, "https": None})   # private network: no proxy
        return True
    except requests.RequestException:
        return False


def _minimax_image_reachable() -> bool:
    """ComfyUI with the MiniMax H3-Image models (h3_image_studio), the other frame engine."""
    return ComfyClient(h3_image_config.COMFY_URL).is_up()


def _local_runner_usable() -> bool:
    """The sd-cli fallback: runner and model must both be readable by this user.
    os.access answers False for a missing or unreadable path instead of raising."""
    return os.access(h3.DEFAULT_RUNNER, os.R_OK) and os.access(h3.DEFAULT_MODEL, os.R_OK)


def _capabilities() -> dict:
    return {
        "image_api_key": _openai_key_configured(),
        "minimax_image": _minimax_image_reachable(),
        "voice_api_key": _elevenlabs_key_configured(),
        "gpu_render": _h3_server_reachable() or _local_runner_usable(),
        "sfx_model": sfx_stable_audio_client.model_ready(),
        "ffmpeg": shutil.which("ffmpeg") is not None,
    }


def _run_stage(project_id: str, d: Path, stage: str, args: list[str]) -> dict:
    """Run one stage of the bench script. One stage per project at a time."""
    with _running_lock:
        if project_id in _running:
            raise HTTPException(409, f"'{_running[project_id]}' is already running for this project")
        _running[project_id] = stage
    try:
        cmd = [sys.executable, str(Path(h3.__file__)), stage,
               "--manifest", str(d / "manifest.json"), "--output-dir", str(d), *args]
        try:
            proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True,
                                  timeout=_TIMEOUT_S[stage])
        except subprocess.TimeoutExpired:
            raise HTTPException(502, f"{stage} timed out after {_TIMEOUT_S[stage] // 60} min")
        if proc.returncode != 0:
            raise HTTPException(422, (proc.stderr or proc.stdout).strip() or f"{stage} failed")
        return {"stage": stage, "log": proc.stdout.strip()}
    finally:
        with _running_lock:
            _running.pop(project_id, None)


def _valid_scenes(data: dict, ids: list[str]) -> bool:
    """False for unknown ids, so the script reports them with its own message."""
    return set(ids) <= {sc["id"] for sc in data["scenes"]}


def _scene_args(scene: list[str]) -> list[str]:
    return [f"--scene={sid}" for sid in scene]


def _require(ok: bool, why: str) -> None:
    if not ok:
        raise HTTPException(503, why)


# ------------------------------------------------------------------ models
class ProjectIn(BaseModel):
    style: str = ""
    look: str = "illustrated"        # "illustrated" | "realistic": picks the image/video prompt vocabulary (validated by the loader)
    language: str = "English"        # the spoken language: named in the speech tag H3 is given
    format: str = "narrated"         # "narrated" | "presenter" | "dialogue": dialogue speakers address each other, not the camera
    brief: str = ""                  # what the video explains, kept so the AI stages can be run again on a saved project
    audience: str = ""
    visual_style: str = ""           # the extra visual direction given to the style stage
    voices: dict[str, str] = Field(default_factory=dict)   # speaking character -> ElevenLabs voice id
    library: dict[str, str] = Field(default_factory=dict)  # character name -> character library id (a real photograph)
    clip_seconds: int = Field(default=h3.DEFAULT_CLIP_SECONDS, ge=h3.MIN_CLIP_SECONDS, le=h3.MAX_CLIP_SECONDS)
    # ^ length of every clip (a shot is two): the render, the narration and dialogue lengths and the final cut follow it
    scenes: list[dict] = Field(min_length=1)
    sheet: dict | None = None        # optional style/asset reference page, see the pipeline guide


class SheetIn(BaseModel):
    execute: bool = False
    replace: bool = False            # delete the current sheet first (only before any frame exists)
    image_quality: str = Field(default="medium", pattern="^(low|medium|high)$")


class MinimaxSettings(BaseModel):
    """How a middle/end frame is drawn on MiniMax H3-Image. The defaults are the model's official recipe at 1 MP."""
    minimax_megapixels: Literal[1, 4, 8, 16, 24] = 4
    minimax_steps: int = Field(default=h3_image_config.DEFAULT_STEPS, ge=1, le=100)
    minimax_cfg: float = Field(default=h3_image_config.DEFAULT_CFG, ge=0, le=20)
    minimax_seed: int = Field(default=900, ge=0, lt=2 ** 32)
    minimax_enhance: bool = True     # MiniMax's prompt writer looks at the frame and writes the edit prompt

    def stage_args(self) -> list[str]:
        return ["--minimax-megapixels", str(self.minimax_megapixels), "--minimax-steps", str(self.minimax_steps),
                "--minimax-cfg", str(self.minimax_cfg), "--minimax-seed", str(self.minimax_seed),
                "--minimax-enhance" if self.minimax_enhance else "--no-minimax-enhance"]


class FramesIn(MinimaxSettings):
    execute: bool = False
    scene: list[str] = []
    image_quality: str = Field(default="medium", pattern="^(low|medium|high)$")
    workers: int = Field(default=4, ge=1, le=8)    # scenes generated at the same time
    replace: bool = False            # delete the selected scenes' existing frames first
    frame_engine: str = Field(default="gpt", pattern="^(gpt|gpt_minimax)$")   # gpt_minimax: middle/end frames on MiniMax H3-Image


class RegenerateFrameIn(MinimaxSettings):
    image_quality: str = Field(default="medium", pattern="^(low|medium|high)$")
    prompt: str = Field(default="", max_length=8000)   # your own wording for this frame (for a MiniMax frame its finished prompt, used as it is); empty = the written prompt


class EditFrameIn(BaseModel):
    image_quality: str = Field(default="medium", pattern="^(low|medium|high)$")
    instruction: str = Field(min_length=1, max_length=4000)   # what to change in the current start frame


class AiUsageIn(BaseModel):
    """What the AI writing stages used while this storyboard was a draft (they run before it is saved)."""
    stage: str = Field(pattern="^(script|style|frames|lines|outline)$")
    model: str = Field(max_length=60)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


class AiUsageListIn(BaseModel):
    usage: list[AiUsageIn] = Field(max_length=200)


class VoiceIn(BaseModel):
    execute: bool = False
    scene: list[str] = []


class NarrateIn(VoiceIn):
    replace: bool = False            # delete the selected scenes' narration first, to voice it again


class SfxIn(VoiceIn):
    replace: bool = False            # delete the selected scenes' sound effects first, to make them again
    provider: Literal["stable_audio", "elevenlabs"] = "stable_audio"   # who makes the sounds: this GPU (free) or ElevenLabs (paid)


class RenderIn(BaseModel):
    execute: bool = False
    scene: list[str] = []
    steps: int = Field(default=h3.DEFAULT_STEPS, ge=1, le=50)
    replace: bool = False            # delete the selected scenes' existing clips first
    resolution: str = Field(default=h3.DEFAULT_RESOLUTION, pattern=r"^\d{3,4}[Pp]$")
    seed: int = 900


# ------------------------------------------------------------------ UI
@router.get("/", include_in_schema=False)
def ui_index() -> FileResponse:
    return FileResponse(UI_ROOT / "index.html", media_type="text/html")


@router.get("/ui/{filename}", include_in_schema=False)
def ui_asset(filename: str) -> FileResponse:
    if filename not in _UI_ASSETS:
        raise HTTPException(404, "unknown UI asset")
    return FileResponse(UI_ROOT / filename, media_type=_UI_ASSETS[filename])


# ------------------------------------------------------------------ API
@router.get("/defaults")
def defaults() -> dict:
    return {
        "example": json.loads(EXAMPLE_MANIFEST.read_text(encoding="utf-8")),
        "sheet_example": json.loads(SHEET_EXAMPLE_MANIFEST.read_text(encoding="utf-8")),
        "vox_example": json.loads(VOX_EXAMPLE_MANIFEST.read_text(encoding="utf-8")),
        "vox_phishing_example": json.loads(VOX_PHISHING_EXAMPLE_MANIFEST.read_text(encoding="utf-8")),
        "capabilities": _capabilities(),
        "script_defaults": {"image_model": "gpt-image-2", "image_size": "1536x864",
                            "clip_seconds": h3.DEFAULT_CLIP_SECONDS, "min_clip_seconds": h3.MIN_CLIP_SECONDS,
                            "max_clip_seconds": h3.MAX_CLIP_SECONDS,
                            "steps": h3.DEFAULT_STEPS, "resolution": h3.DEFAULT_RESOLUTION,
                            "music_volume": 0.10},
    }


def _character_library() -> Path:
    from app.libraries import character_library_root
    return character_library_root()


def _library_entries() -> dict:
    from app.libraries import load_character_index
    root = _character_library()
    if not (root / "index.json").is_file():
        raise HTTPException(503, f"no character library on this machine ({root})")
    return {e.char_id: e for e in load_character_index(root)}


def _copy_library_photos(d: Path, library: dict[str, str]) -> None:
    """Copy each cast character's photograph into the project (as PNG, which the image API takes), so the
    project carries its own references. Done before the manifest is replaced: a bad id leaves it untouched."""
    if not library:
        return
    from PIL import Image
    entries, root = _library_entries(), _character_library()
    unknown = sorted({cid for cid in library.values() if cid not in entries})
    if unknown:
        raise HTTPException(422, "unknown character library id: " + ", ".join(unknown))
    for name, char_id in library.items():
        source = root / entries[char_id].image_path
        if not source.is_file():
            raise HTTPException(422, f"the library image for {char_id} is missing: {source.name}")
        target = h3.character_path(d, name)
        target.parent.mkdir(exist_ok=True)
        with Image.open(source) as im:
            im.convert("RGB").save(target, format="PNG")


def _write_manifest(d: Path, body: ProjectIn) -> None:
    """Validate with the script's own loader, then replace manifest.json atomically."""
    candidate = d / "manifest.candidate.json"
    candidate.write_text(json.dumps(body.model_dump(exclude_none=True), indent=2, ensure_ascii=False),
                         encoding="utf-8")
    try:
        h3.load_manifest(candidate)
        _copy_library_photos(d, body.library)
    except (ValueError, HTTPException) as exc:
        candidate.unlink()
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(422, str(exc))
    os.replace(candidate, d / "manifest.json")


@router.post("/projects")
def create_project(body: ProjectIn) -> dict:
    project_id = f"fs_{uuid.uuid4().hex[:8]}"
    d = _project_dir(project_id, must_exist=False)
    d.mkdir(parents=True)
    try:
        _write_manifest(d, body)
    except HTTPException:
        shutil.rmtree(d)
        raise
    return {"project_id": project_id}


@router.put("/projects/{project_id}")
def update_project(project_id: str, body: ProjectIn) -> dict:
    """Replace the storyboard of an existing project (prompts, descriptions, uploads list).
    Frames and clips on disk are kept; they are matched by scene id."""
    d = _project_dir(project_id)
    if project_id in _running:
        raise HTTPException(409, f"'{_running[project_id]}' is running for this project")
    _write_manifest(d, body)
    return {"manifest": _manifest(d), "status": _status(project_id, d)}


@router.post("/projects/{project_id}/ai-usage")
def record_ai_usage(project_id: str, body: AiUsageListIn) -> dict:
    """Write the tokens the AI stages used into this project's cost log. Priced here, not by the page."""
    d = _project_dir(project_id)
    for u in body.usage:
        costs.record_tokens(d, layer="L2", provider="openai", model=u.model,
                            usage={"input_tokens": u.input_tokens, "output_tokens": u.output_tokens}, asset=u.stage)
    return {"status": _status(project_id, d)}


_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
MAX_IMAGE_BYTES = 25 * 1024 * 1024


@router.post("/projects/{project_id}/frames/{scene_id}/{phase}")
def upload_frame(project_id: str, scene_id: str, phase: str, file: UploadFile = File(...)) -> dict:
    """Use your own image for one frame (start, middle or end) instead of generating it.
    Stored as the same PNG the pipeline would have generated, so every later stage works unchanged."""
    d = _project_dir(project_id)
    scene = next((sc for sc in _manifest(d)["scenes"] if sc["id"] == scene_id), None)
    if scene is None:
        raise HTTPException(404, f"unknown scene '{scene_id}'")
    if phase not in h3.scene_frames(scene):
        raise HTTPException(422, f"scene '{scene_id}' has no '{phase}' frame")
    if project_id in _running:
        raise HTTPException(409, f"'{_running[project_id]}' is running for this project")
    if Path(file.filename or "").suffix.lower() not in _IMAGE_SUFFIXES:
        raise HTTPException(422, f"only {', '.join(sorted(_IMAGE_SUFFIXES))} images are accepted")
    raw = file.file.read(MAX_IMAGE_BYTES + 1)
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(422, "image exceeds 25 MB")
    from PIL import Image, UnidentifiedImageError
    import io
    try:
        with Image.open(io.BytesIO(raw)) as im:
            rgb = im.convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(422, "not a readable image")
    target = h3.frame_path(d, scene_id, phase)
    target.parent.mkdir(parents=True, exist_ok=True)
    rgb.save(target, format="PNG")
    return {"saved": f"images/{target.name}", "size": list(rgb.size), "status": _status(project_id, d)}


@router.get("/projects")
def list_projects() -> list[dict]:
    if not FS_ROOT.is_dir():
        return []
    rows = []
    for d in FS_ROOT.iterdir():
        if _ID_RE.match(d.name) and (d / "manifest.json").is_file():
            rows.append({"project_id": d.name, "scenes": len(json.loads(
                (d / "manifest.json").read_text(encoding="utf-8"))["scenes"]),
                "mtime": d.stat().st_mtime})
    return sorted(rows, key=lambda r: r["mtime"], reverse=True)


def _video_prompts(data: dict) -> dict:
    """The exact prompt H3 will be sent for every half, built by the same function the render uses
    (so a speaking half shows its <d>line</d>). A half that cannot be built shows why."""
    out = {}
    for scene in data["scenes"]:
        row = {}
        for phase, _, _ in h3.scene_halves(scene):
            try:
                row[phase] = {"prompt": h3.video_prompt(data, scene, phase)}
            except (ValueError, KeyError) as exc:
                row[phase] = {"error": str(exc)}
        out[scene["id"]] = row
    return out


def _frame_prompts(d: Path, data: dict) -> dict:
    """What every generated frame is told. `prompt` is the full GPT prompt (the start frame always uses it); a middle
    or end frame is an edit of the frame before it: `edit` is the instruction the prompt writer starts from and
    `minimax` is the prompt MiniMax was really given (None until it has been written)."""
    out = {}
    for scene in data["scenes"]:
        row = {}
        for phase in h3.generated_frames(scene):
            try:
                row[phase] = {"prompt": h3.image_prompt(data, scene, phase),
                              **({"edit": h3.edit_instruction(data, scene, phase),
                                  "minimax": h3.saved_minimax_prompt(d, scene["id"], phase)}
                                 if phase in h3.MINIMAX_PHASES else {})}
            except (ValueError, KeyError) as exc:
                row[phase] = {"error": f"missing {exc}"}
        out[scene["id"]] = row
    return out


@router.get("/projects/{project_id}")
def get_project(project_id: str) -> dict:
    d = _project_dir(project_id)
    data = _manifest(d)
    return {"manifest": data, "status": _status(project_id, d), "capabilities": _capabilities(),
            "video_prompts": _video_prompts(data), "frame_prompts": _frame_prompts(d, data)}


@router.post("/projects/{project_id}/sheet")
def run_sheet(project_id: str, body: SheetIn) -> dict:
    """Stage 'sheet': the one reference page every start frame is generated from.
    Review it (GET .../files/{id}/images/style_sheet.png) before running frames."""
    d = _project_dir(project_id)
    if "sheet" not in _manifest(d):
        raise HTTPException(409, "this storyboard has no 'sheet' section")
    if body.execute:
        _require(_capabilities()["image_api_key"],
                 "no OpenAI key: set HEYHI_OPENAI_API_KEY or OPENAI_API_KEY (environment or repo .env)")
        if body.replace and _exists(h3.sheet_path(d)):
            if any(f for s in _status(project_id, d)["scenes"] for f in s["frames"].values() if f):
                raise HTTPException(409, "frames already exist from this sheet; delete them before replacing it")
            h3.sheet_path(d).unlink()
    out = _run_stage(project_id, d, "sheet", ["--image-quality", body.image_quality,
                                              *(["--execute"] if body.execute else [])])
    return {**out, "status": _status(project_id, d)}


@router.post("/projects/{project_id}/frames")
def run_frames(project_id: str, body: FramesIn) -> dict:
    d = _project_dir(project_id)
    if body.execute:
        caps = _capabilities()
        _require(caps["image_api_key"],
                 "no OpenAI key: set HEYHI_OPENAI_API_KEY or OPENAI_API_KEY (environment or repo .env)")
        if body.frame_engine == "gpt_minimax":
            _require(caps["minimax_image"], f"MiniMax H3-Image: ComfyUI is not reachable at {h3_image_config.COMFY_URL} "
                                            "(set H3_COMFY_URL and restart)")
    if body.replace and body.execute:         # a preview never deletes anything
        data = _manifest(d)
        for scene in h3.selected_scenes(data, body.scene) if _valid_scenes(data, body.scene) else []:
            for phase in h3.scene_frames(scene):
                h3.frame_path(d, scene["id"], phase).unlink(missing_ok=True)
    out = _run_stage(project_id, d, "frames",
                     [*_scene_args(body.scene), "--image-quality", body.image_quality,
                      "--workers", str(body.workers), "--frame-engine", body.frame_engine,
                      *body.stage_args(), *(["--execute"] if body.execute else [])])
    return {**out, "status": _status(project_id, d)}


@router.post("/projects/{project_id}/frames/{scene_id}/{phase}/minimax-prompt")
def write_minimax_prompt(project_id: str, scene_id: str, phase: str) -> dict:
    """Write the prompt MiniMax would be given for a middle or end frame, from the frame before it as it is now, and
    keep it so it can be read and changed before the frame is drawn. Draws nothing."""
    d = _project_dir(project_id)
    data = _manifest(d)
    scene = next((sc for sc in data["scenes"] if sc["id"] == scene_id), None)
    if scene is None:
        raise HTTPException(404, f"unknown scene '{scene_id}'")
    if phase not in h3.MINIMAX_PHASES or phase not in h3.scene_frames(scene):
        raise HTTPException(422, f"scene '{scene_id}' has no middle or end frame called '{phase}'")
    source = h3.frame_path(d, scene_id, "start" if phase == "middle" else "middle")
    if not source.is_file():
        raise HTTPException(409, f"the frame before it ({source.stem.rsplit('_', 1)[1]}) does not exist yet: the prompt is written by looking at it")
    _require(_capabilities()["minimax_image"], f"MiniMax H3-Image: ComfyUI is not reachable at {h3_image_config.COMFY_URL} "
                                               "(set H3_COMFY_URL and restart)")
    with _running_lock:                        # the prompt writer unloads the image model: never under a running render
        if project_id in _running:
            raise HTTPException(409, f"'{_running[project_id]}' is running for this project")
        _running[project_id] = "minimax-prompt"
    try:
        writer = h3.make_minimax_frames()
        prompt = writer.write_prompt(h3.edit_instruction(data, scene, phase), source, h3.frame_path(d, scene_id, phase))
        path = h3.minimax_prompt_path(d, scene_id, phase)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(prompt, encoding="utf-8")
    finally:
        with _running_lock:
            _running.pop(project_id, None)
    return {"prompt": prompt}


@router.post("/projects/{project_id}/frames/{scene_id}/{phase}/regenerate")
def regenerate_frame(project_id: str, scene_id: str, phase: str, body: RegenerateFrameIn) -> dict:
    """Draw one frame again: a start frame on the OpenAI image API, a middle or end frame (an edit of the frame
    before it) on MiniMax H3-Image. The old frame is put back if the new one fails."""
    d = _project_dir(project_id)
    scene = next((sc for sc in _manifest(d)["scenes"] if sc["id"] == scene_id), None)
    if scene is None:
        raise HTTPException(404, f"unknown scene '{scene_id}'")
    if phase not in h3.scene_frames(scene):
        raise HTTPException(422, f"scene '{scene_id}' has no '{phase}' frame")
    if phase in h3.uploaded(scene):
        raise HTTPException(422, f"the {phase} frame of '{scene_id}' is your own image: upload a new one instead")
    if project_id in _running:
        raise HTTPException(409, f"'{_running[project_id]}' is running for this project")
    caps = _capabilities()
    _require(caps["image_api_key"], "no OpenAI key: set HEYHI_OPENAI_API_KEY or OPENAI_API_KEY (environment or repo .env)")
    minimax = phase in h3.MINIMAX_PHASES
    if minimax:
        _require(caps["minimax_image"], f"MiniMax H3-Image: ComfyUI is not reachable at {h3_image_config.COMFY_URL} "
                                        "(set H3_COMFY_URL and restart)")
    out = _redraw(project_id, d, h3.frame_path(d, scene_id, phase), lambda _old: _run_stage(
        project_id, d, "frames",
        [f"--scene={scene_id}", "--phase", phase, "--image-quality", body.image_quality,
         "--frame-engine", "gpt_minimax" if minimax else "gpt", *body.stage_args(),
         *(["--prompt", body.prompt.strip()] if body.prompt.strip() else []), "--execute"]))
    return {**out, "status": _status(project_id, d)}


def _redraw(project_id: str, d: Path, target: Path, draw) -> dict:
    """Move the current frame aside, let `draw(old frame or None)` make the new one, and put the old one back if it fails."""
    previous = target.with_suffix(".prev.png")          # still a .png: it is sent to GPT as the picture to edit
    kept = target.is_file()
    if kept:
        target.replace(previous)
    try:
        out = draw(previous if kept else None)
    except BaseException:
        if kept:
            previous.replace(target)
        raise
    previous.unlink(missing_ok=True)
    return out


@router.post("/projects/{project_id}/frames/{scene_id}/start/edit")
def edit_start_frame(project_id: str, scene_id: str, body: EditFrameIn) -> dict:
    """Change the current start frame instead of drawing a new one: GPT gets that picture as its reference and only
    the change you describe. (A middle or end frame already is an edit of the frame before it: use Regenerate.)"""
    d = _project_dir(project_id)
    scene = next((sc for sc in _manifest(d)["scenes"] if sc["id"] == scene_id), None)
    if scene is None:
        raise HTTPException(404, f"unknown scene '{scene_id}'")
    if "start" in h3.uploaded(scene):
        raise HTTPException(422, f"the start frame of '{scene_id}' is your own image: upload a new one instead")
    if not h3.frame_path(d, scene_id, "start").is_file():
        raise HTTPException(409, f"'{scene_id}' has no start frame to edit yet: generate it first")
    if project_id in _running:
        raise HTTPException(409, f"'{_running[project_id]}' is running for this project")
    _require(_capabilities()["image_api_key"], "no OpenAI key: set HEYHI_OPENAI_API_KEY or OPENAI_API_KEY (environment or repo .env)")
    out = _redraw(project_id, d, h3.frame_path(d, scene_id, "start"), lambda old: _run_stage(
        project_id, d, "frames",
        [f"--scene={scene_id}", "--phase", "start", "--image-quality", body.image_quality, "--edit-from", str(old),
         "--prompt", body.instruction.strip(), "--execute"]))
    return {**out, "status": _status(project_id, d)}


@router.post("/projects/{project_id}/render")
def run_render(project_id: str, body: RenderIn) -> dict:
    d = _project_dir(project_id)
    if body.execute:
        _require(_capabilities()["gpu_render"],
                 "no reachable MiniMax server: set MINIMAX_H3_FL2VA_URL (e.g. http://127.0.0.1:8002) or run on the GPU box")
    if body.replace and body.execute:         # a preview never deletes anything
        data = _manifest(d)
        for scene in h3.selected_scenes(data, body.scene) if _valid_scenes(data, body.scene) else []:
            for phase, _, _ in h3.scene_halves(scene):
                h3.clip_path(d, scene["id"], phase).unlink(missing_ok=True)
    out = _run_stage(project_id, d, "render",
                     [*_scene_args(body.scene),
                      "--steps", str(body.steps), "--resolution", body.resolution,
                      "--seed", str(body.seed), *(["--execute"] if body.execute else [])])
    return {**out, "status": _status(project_id, d)}


@router.get("/characters")
def list_characters() -> list[dict]:
    """The character library to cast from: real photographs a video keeps exactly (id, name, description,
    tags, image_url)."""
    return [{"char_id": e.char_id, "name": e.name, "description": e.description, "tags": e.tags,
             "image_url": f"/frame-slice/characters/{e.char_id}/image"} for e in _library_entries().values()]


@router.get("/characters/{char_id}/image")
def character_image(char_id: str) -> FileResponse:
    entry = _library_entries().get(char_id)
    if entry is None:
        raise HTTPException(404, "unknown character")
    path = _character_library() / entry.image_path
    if not path.is_file():
        raise HTTPException(404, "image missing")
    return FileResponse(path, headers={"Cache-Control": "private, max-age=86400"})   # library photos hardly ever change


@router.get("/voices")
def list_voices() -> list[dict]:
    """The ElevenLabs voices a character or the narrator can be given (id, name, gender, languages,
    preview_url: a free sample clip the front end plays before the user chooses)."""
    _require(_elevenlabs_key_configured(), "no ElevenLabs API key on this machine (HEYHI_ELEVENLABS_API_KEY)")
    from dotenv import load_dotenv
    load_dotenv(REPO_ROOT / ".env")
    from app.clients.sts_elevenlabs_client import ElevenLabsSTSClient, STSError
    try:
        voices = ElevenLabsSTSClient().list_voices()
    except STSError as exc:
        raise HTTPException(502, str(exc))
    return sorted(({k: v[k] for k in ("voice_id", "name", "gender", "languages", "preview_url")} for v in voices),
                  key=lambda v: (v["name"] or "").lower())


@router.post("/projects/{project_id}/voice")
def run_voice(project_id: str, body: VoiceIn) -> dict:
    """Stage 'voice': give each speaking clip its character's voice (ElevenLabs speech-to-speech,
    paid with execute). Needs the clips rendered and a voice chosen per speaking character."""
    d = _project_dir(project_id)
    if body.execute:
        _require(_capabilities()["ffmpeg"], "ffmpeg is not installed on this machine")
        _require(_elevenlabs_key_configured(), "no ElevenLabs API key on this machine (HEYHI_ELEVENLABS_API_KEY)")
    out = _run_stage(project_id, d, "voice",
                     [*_scene_args(body.scene), *(["--execute"] if body.execute else [])])
    return {**out, "status": _status(project_id, d)}


@router.post("/projects/{project_id}/narrate")
def run_narrate(project_id: str, body: NarrateIn) -> dict:
    """Stage 'narrate': the narrator voices the lines of every shot where no character speaks on screen
    (ElevenLabs text-to-speech, paid with execute). Needs the narrator voice chosen and each line written."""
    d = _project_dir(project_id)
    if body.execute:
        _require(_capabilities()["ffmpeg"], "ffmpeg is not installed on this machine")
        _require(_elevenlabs_key_configured(), "no ElevenLabs API key on this machine (HEYHI_ELEVENLABS_API_KEY)")
        if body.replace:                      # only the narration: frames and clips are untouched
            data = _manifest(d)
            for scene in h3.selected_scenes(data, body.scene) if _valid_scenes(data, body.scene) else []:
                for phase in h3.narrated_halves(scene):
                    h3.narration_path(d, scene["id"], phase).unlink(missing_ok=True)
    out = _run_stage(project_id, d, "narrate",
                     [*_scene_args(body.scene), *(["--execute"] if body.execute else [])])
    return {**out, "status": _status(project_id, d)}


@router.post("/projects/{project_id}/sfx")
def run_sfx(project_id: str, body: SfxIn) -> dict:
    """Stage 'sfx': decides the sound effects from the rendered clips and makes them. A vision model watches each
    rendered clip (a few OpenAI calls, once per clip): software measures when things move in it, and the model says what
    each movement is and what it would sound like (or that it has no sound), plus an ambience for the place; each sound
    is placed at the start of its measured movement, and only what the model is confident about is kept. The
    sounds are then made by Stable Audio Open on this machine's GPU (free, but it needs the model and a GPU here) or
    by ElevenLabs (`provider`, paid per sound, no GPU). Preview lists the
    plan without loading anything or calling anything."""
    d = _project_dir(project_id)
    if body.execute:
        _require(_capabilities()["ffmpeg"], "ffmpeg is not installed on this machine")
        if body.provider == "elevenlabs":
            _require(_elevenlabs_key_configured(), "no ElevenLabs API key on this machine (HEYHI_ELEVENLABS_API_KEY)")
        else:
            _require(sfx_stable_audio_client.model_ready(),
                     f"Stable Audio Open is not installed at {sfx_stable_audio_client.model_dir()} (STABLE_AUDIO_OPEN_DIR)")
        data = _manifest(d)
        scenes = h3.selected_scenes(data, body.scene) if _valid_scenes(data, body.scene) else []
        if body.replace:                      # only the effects and what was decided about them: frames, clips and voices are untouched
            for scene in scenes:
                for phase, _, _ in h3.scene_halves(scene):
                    h3.sfx_path(d, scene["id"], phase).unlink(missing_ok=True)
                    h3.sfx_plan_path(d, scene["id"], phase).unlink(missing_ok=True)
        if any(h3.sfx_plan(d, scene["id"], phase) is None for scene in scenes for phase, _, _ in h3.scene_halves(scene)):
            _require(_openai_key_configured(), "no OpenAI API key on this machine (HEYHI_OPENAI_API_KEY): needed to watch "
                                               "each clip and decide its sound effects")
    out = _run_stage(project_id, d, "sfx",
                     [*_scene_args(body.scene), "--sfx-provider", body.provider, *(["--execute"] if body.execute else [])])
    return {**out, "status": _status(project_id, d)}


def _save_audio(d: Path, kind: str, upload: UploadFile) -> Path:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in _AUDIO_SUFFIXES:
        raise HTTPException(422, f"{kind}: only {', '.join(sorted(_AUDIO_SUFFIXES))} accepted")
    folder = d / "inputs"
    folder.mkdir(exist_ok=True)
    for old in folder.glob(f"{kind}.*"):
        old.unlink()
    target = folder / f"{kind}{suffix}"
    written = 0
    with target.open("wb") as fh:
        while chunk := upload.file.read(1 << 20):
            written += len(chunk)
            if written > MAX_AUDIO_BYTES:
                fh.close()
                target.unlink()
                raise HTTPException(422, f"{kind}: file exceeds 100 MB")
            fh.write(chunk)
    return target


@router.post("/projects/{project_id}/assemble")
def run_assemble(
    project_id: str,
    execute: bool = Form(False),
    replace: bool = Form(False),
    music_volume: float = Form(0.10),
    sfx_volume: float = Form(h3.DEFAULT_SFX_VOLUME),
    subtitles: str = Form("boxed"),
    output_resolution: str = Form("720P"),
    voice: UploadFile | None = File(None),
    music: UploadFile | None = File(None),
) -> dict:
    d = _project_dir(project_id)
    if voice and voice.filename:
        _save_audio(d, "voice", voice)
    if music and music.filename:
        _save_audio(d, "music", music)
    if subtitles not in h3.SUBTITLE_METHODS:
        raise HTTPException(400, f"subtitles must be one of {', '.join(h3.SUBTITLE_METHODS)}")
    if output_resolution not in h3.OUTPUT_SIZES:
        raise HTTPException(400, f"output_resolution must be one of {', '.join(h3.OUTPUT_SIZES)}")
    args = ["--music-volume", str(music_volume), "--sfx-volume", str(sfx_volume), "--subtitles", subtitles,
            "--output-resolution", output_resolution]
    for kind in ("voice", "music"):
        saved = next((d / "inputs").glob(f"{kind}.*"), None) if (d / "inputs").is_dir() else None
        if saved:
            args += [f"--{kind}", str(saved)]
    final = d / "final" / "video.mp4"
    if execute:
        _require(_capabilities()["ffmpeg"], "ffmpeg is not installed on this machine")
        if replace and final.exists():
            final.unlink()
    out = _run_stage(project_id, d, "assemble", [*args, *(["--execute"] if execute else [])])
    return {**out, "status": _status(project_id, d)}


@router.get("/files/{project_id}/{relative_path:path}")
def project_file(project_id: str, relative_path: str, request: Request) -> Response:
    d = _project_dir(project_id)
    target = (d / relative_path).resolve()
    try:
        target.relative_to(d.resolve())
    except ValueError:
        raise HTTPException(400, "path escapes its directory")
    if target.suffix.lower() not in _SERVABLE:
        raise HTTPException(404, "file type not served")
    if not target.is_file():
        raise HTTPException(404, "file not found")
    # no-cache = the browser may keep the file but asks first (If-None-Match), and an unchanged file answers 304 with
    # no body. Frames, clips and the final video change under the same name, so a plain max-age would show stale ones.
    stat = target.stat()
    etag = f'"{stat.st_mtime_ns:x}-{stat.st_size:x}"'
    headers = {"Cache-Control": "no-cache", "ETag": etag}
    if etag in {t.strip() for t in request.headers.get("if-none-match", "").split(",")}:
        return Response(status_code=304, headers=headers)
    return FileResponse(target, headers=headers)
