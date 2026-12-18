"""Generate reviewable start/middle/end art, then render two H3 FL2VA clips per scene.

See docs/frame-slice-pipeline.md. No paid API or GPU call happens without --execute.
"""

from __future__ import annotations

import argparse
import base64
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
from html import escape

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNNER = ROOT / "bench/run_h3_bf16.py"
DEFAULT_MODEL = Path("/srv/models/minimax/gguf/minimax_h3_fl2va_pruned-Q4_K.gguf")
DEFAULT_LORA = Path("/srv/models/minimax/turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors")
DEFAULT_RESOLUTION = "768P"   # server renders (the web UI shows and sends these)
DEFAULT_STEPS = 12
LOCAL_STEPS = 4   # sd-cli runs with the turbo LoRA; a normal sd-server defaults to 8
# The manifest's "look" picks the wording that is style-specific: an illustrated storyboard
# is told to keep line weight and palette, a realistic one to keep faces, clothing and
# lighting. "illustrated" is the default and its text is the original, unchanged.
LOOKS = ("illustrated", "realistic", "slides")
LOOK_TEXT = {
    "illustrated": {
        "art_rules": (
            "16:9 flat educational illustration. Keep the established composition, "
            "character identity, object count, line weight and palette. Make the described "
            "action visibly different at thumbnail size. Leave the bottom 12 percent "
            "quiet for subtitles. No words, letters, numbers, labels, logos, watermark, "
            "fake writing or captions."),
        "sheet_intro": "Create a 16:9 style and asset reference page for an animated educational video. ",
        "sheet_items": (("characters", "Recurring characters, each drawn large in a neutral pose"),
                        ("props", "Props and objects the video may reuse, drawn separately"),
                        ("backgrounds", "Background tints or settings, as small separate panels")),
        "sheet_rules": (
            "This is a reference page for an illustrator, not a scene. Lay out the items in a "
            "clean grid on a plain background with generous spacing, each item drawn large and "
            "complete, nothing overlapping. Draw every item in exactly the same illustration "
            "style, line weight and palette. No words, letters, numbers, labels, logos or "
            "watermark anywhere on the page."),
        "start_reuse": "color palette, illustration style, line weight, character designs and props",
        "start_reuse_library": "color palette, illustration style, line weight and props",
        "scene_noun": "educational animation scene",
        "video_noun": "One continuous animated educational illustration. ",
        "video_keep": "Preserve identities, layout and palette. ",
        "take_noun": "One continuous animated take",
        "speak_keep": "The room, its colors and lighting stay exactly the same.",
        "edit_keep": "",
    },
    "realistic": {
        "art_rules": (
            "16:9 photorealistic frame with natural lighting and real-world proportions and "
            "materials. Keep the established composition, each person's face, hair and clothing, "
            "object count and lighting. Make the described action visibly different at thumbnail "
            "size. Leave the bottom 12 percent quiet for subtitles. No words, letters, numbers, "
            "labels, logos, watermark, fake writing or captions; screens and boards stay blank "
            "or show a plain image."),
        "sheet_intro": "Create a 16:9 photographic style and asset reference page for a realistic video. ",
        "sheet_items": (("characters", "Recurring people, each shown large, full or half body, in a neutral pose on a plain studio background"),
                        ("props", "Props and objects the video may reuse, photographed separately on a plain background"),
                        ("backgrounds", "Locations and settings, as small separate panels")),
        "sheet_rules": (
            "This is a reference page for a film's art department, not a scene. Lay out the items "
            "in a clean grid on a plain neutral background with generous spacing, each item shown "
            "large and complete, nothing overlapping. Show every item photographed in the same "
            "realistic style and lighting. No words, letters, numbers, labels, logos or "
            "watermark anywhere on the page."),
        "start_reuse": "color palette, photographic style, lighting, people's faces and clothing, and props",
        "start_reuse_library": "color palette, photographic style, lighting, props and settings",
        "scene_noun": "video scene",
        "video_noun": "One continuous realistic video shot. ",
        "video_keep": "Preserve identities, faces, clothing, layout and lighting. ",
        "take_noun": "One continuous realistic take",
        "speak_keep": "The room, its colors and lighting stay exactly the same.",
        "edit_keep": "",
    },
    # A presentation: every frame is a finished slide (its text drawn by the image model) with the
    # presenter chest-up in a round bubble. The video model only animates: the presenter speaking,
    # and highlights on the slide (a circle drawn round a number, an arrow, a reveal).
    "slides": {
        "art_rules": (
            "16:9 presentation slide with a clean modern design. Draw the slide's text as crisp, "
            "correctly spelled, perfectly legible type, only where the scene description gives it, "
            "spelled exactly as written there; no other, extra or garbled text, no logos, no "
            "watermark. The presenter appears chest-up (head, shoulders and upper chest only) inside "
            "a circular bubble with a thin border in the bottom-right corner, about a fifth of the "
            "slide height, facing the camera. Slide content never goes under the bubble."),
        # Slides after the first: drawn without the presenter; the first slide's bubble is pasted in by code.
        "art_rules_no_presenter": (
            "16:9 presentation slide with a clean modern design. Draw the slide's text as crisp, "
            "correctly spelled, perfectly legible type, only where the scene description gives it, "
            "spelled exactly as written there; no other, extra or garbled text, no logos, no "
            "watermark. There is NO person anywhere on the slide: no face, head, hands, photo or avatar, "
            "and no circle or bubble for one. Keep the bottom-right corner of the slide (a square about "
            "a quarter of the slide's height) completely empty, in the plain slide background: "
            "no content, shapes or text there."),
        "sheet_intro": "Create a 16:9 slide-design reference page for a presentation deck. ",
        "sheet_items": (("props", "Icons, shapes, arrows, callouts and chart styles the slides may reuse, drawn separately"),
                        ("backgrounds", "Slide layouts and background treatments, as small separate panels")),
        "sheet_rules": (
            "This is a design reference page, not a slide. Lay out the items in a clean grid with "
            "generous spacing, each shown large and complete, nothing overlapping, all in exactly the "
            "same design style, typography feel and palette. Show any text only as plain gray bars: no "
            "readable words, letters, numbers, logos or watermark anywhere on the page."),
        "start_reuse": "color palette, design style, typography feel, layout grid, icon and chart style",
        "start_reuse_library": "color palette, design style, typography feel, layout grid, icon and chart style",
        "scene_noun": "presentation slide",
        "video_noun": "One continuous animated presentation slide. ",
        "video_keep": "Keep the slide's layout, text and colors and the presenter's face exactly. ",
        "take_noun": "One continuous presentation take",
        "speak_keep": ("The slide's layout, text, colors and background stay exactly the same; only the animation "
                       "described above moves on the slide. The presenter stays chest-up inside the circular "
                       "bubble in the bottom-right corner."),
        "edit_keep": (" The slide's layout, background and every piece of text stay exactly as in Image 1 and keep "
                      "their position, except for the described change. The presenter bubble stays in place."),
    },
}
ART_RULES = LOOK_TEXT["illustrated"]["art_rules"]


def look_text(data: dict) -> dict:
    return LOOK_TEXT[data.get("look", "illustrated")]


def server_url_from_env() -> str | None:
    """The FL2VA sd-server URL, from the environment or the repo .env."""
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    return os.getenv("MINIMAX_H3_FL2VA_URL") or os.getenv("MINIMAX_H3_URL") or None


def h3_client(server_url: str, steps: int | None, resolution: str | None = None):
    """The Atlas MiniMax H3 client, pointed at one FL2VA server."""
    sys.path.insert(0, str(ROOT))
    from app.clients.video_minimax_h3_client import MinimaxH3Client
    return MinimaxH3Client(base_url=server_url, fl2va_url=server_url, steps=steps, resolution=resolution)


SHEET_LISTS = ("characters", "props", "backgrounds")


PHASES = ("start", "middle", "end")
KINDS = ("action", "visual", "speaking")
NARRATOR = "narrator"
MIN_CLIP_SECONDS, MAX_CLIP_SECONDS = 4, 10     # MiniMax renders no clip shorter than 4 s; whole seconds
DEFAULT_CLIP_SECONDS = 5
MAX_FIT = 1.25                     # a narrator take may be sped up this much to fit its clip
NARRATOR_LEAD = 0.5                # seconds of quiet before the narrator starts, so a shot opens before it is explained
NARRATOR_FADE = 0.12               # the line fades out over this long, so it never ends on a click or hiss
NARRATOR_TAIL = 0.3                # and after the line, so the narrator can breathe before the next one
DEFAULT_SFX_STEPS = 50             # Stable Audio Open: 50 and 100 steps sound the same, 50 takes half the time
DEFAULT_SFX_VOLUME = 0.2           # about -14 dB: effects sit well under the speech (0.35, -9 dB, was too loud)
SFX_FADE_IN = 0.02                 # an effect fades in and out so a slot boundary never clicks
SFX_FADE_OUT = 0.15
# While anyone speaks the effects are pushed down by this compressor (the speech is its key), then come back up.
SFX_DUCK = "threshold=0.03:ratio=6:attack=20:release=350"
# What a clip sounds like is decided after it is rendered, by a vision model watching its frames (sfx_clip_client): an
# ambience for the place and short one-offs for the movements measured in the clip, each at the time it starts. Only what
# it is confident about is kept; with nothing trusted a clip stays silent.
SFX_ONE_SHOT_SECONDS = 2.0         # length of a one-off effect as the model makes it
SFX_AMBIENCE_VOLUME = 0.5          # ambience sits under the one-offs
SFX_MIN_ROOM = 0.5                 # a one-off needs at least this much clip left after its moment, or it is cut off
SFX_MIN_GAP = 0.4                  # two one-offs closer than this are one movement seen twice
SFX_ONSET_DB = -35.0               # a generated sound "starts" at the first 10 ms louder than this (and 30 dB under its peak)


def scene_frames(scene: dict) -> tuple[str, ...]:
    """Frames a scene has: start/middle/end, or just start/end for a 'pair' shot."""
    return ("start", "end") if scene.get("shape") == "pair" else PHASES


def scene_halves(scene: dict) -> list[tuple[str, str, str]]:
    """(clip phase, first frame, last frame) per render. A normal scene is two renders
    that share the middle frame; a 'pair' shot is one render from start to end."""
    if scene.get("shape") == "pair":
        return [("a", "start", "end")]
    return [("a", "start", "middle"), ("b", "middle", "end")]


def uploaded(scene: dict) -> list[str]:
    return scene.get("upload", [])


def generated_frames(scene: dict) -> list[str]:
    return [p for p in scene_frames(scene) if p not in uploaded(scene)]


def uses_style(scene: dict) -> bool:
    """Whether the global style text reaches a prompt for this scene."""
    return bool(generated_frames(scene)) or any(
        not scene.get(f"video_prompt_{phase}") for phase, _, _ in scene_halves(scene))


def validate_scene(scene: dict) -> None:
    sid = scene["id"]
    shape = scene.get("shape")
    if scene.get("kind", "action") not in KINDS:
        raise ValueError(f"Scene {sid}: 'kind' must be one of {', '.join(KINDS)}")
    if shape not in (None, "pair"):
        raise ValueError(f"Scene {sid}: 'shape' can only be 'pair'")
    frames = scene_frames(scene)
    up = scene.get("upload", [])
    if not isinstance(up, list) or any(p not in frames for p in up) or len(set(up)) != len(up):
        raise ValueError(f"Scene {sid}: 'upload' must list some of {list(frames)}")
    if shape == "pair" and not {"start", "end"} <= set(up):
        raise ValueError(f"Scene {sid}: a start/end pair is for your own frames; list both in 'upload'")
    for phase, _, _ in scene_halves(scene):
        custom = scene.get(f"video_prompt_{phase}")
        if custom is not None and (not isinstance(custom, str) or not custom.strip()):
            raise ValueError(f"Scene {sid}: 'video_prompt_{phase}' must be a nonempty string")
    if shape == "pair" and not scene.get("video_prompt_a"):
        raise ValueError(f"Scene {sid} needs 'video_prompt_a': the prompt that animates start to end")
    needed = list(generated_frames(scene))
    if shape != "pair":
        if "middle" not in up or not scene.get("video_prompt_a"):
            needed.append("motion_a")
        if "end" not in up or not scene.get("video_prompt_b"):
            needed.append("motion_b")
    for field in needed:
        if not isinstance(scene.get(field), str) or not scene[field].strip():
            raise ValueError(f"Scene {sid} needs nonempty '{field}'")


def validate_sheet(sheet: object) -> None:
    """The optional style sheet: palette text plus lists of characters, props and
    background tints/settings. At least one must be filled in."""
    if not isinstance(sheet, dict):
        raise ValueError("'sheet' must be an object")
    if sheet.get("palette") is not None and not isinstance(sheet["palette"], str):
        raise ValueError("sheet.palette must be a string")
    for field in SHEET_LISTS:
        items = sheet.get(field, [])
        if not isinstance(items, list) or not all(isinstance(i, str) and i.strip() for i in items):
            raise ValueError(f"sheet.{field} must be a list of nonempty strings")
    if not (sheet.get("palette") or "").strip() and not any(sheet.get(f) for f in SHEET_LISTS):
        raise ValueError("sheet needs a palette or at least one character, prop or background")


def load_manifest(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("scenes"), list) or not data["scenes"]:
        raise ValueError("Manifest needs a nonempty 'scenes' list")
    if not isinstance(data.get("style", ""), str):
        raise ValueError("'style' must be a string")
    if data.get("look", "illustrated") not in LOOKS:
        raise ValueError(f"'look' must be one of {', '.join(LOOKS)}")
    clip = data.get("clip_seconds", DEFAULT_CLIP_SECONDS)
    if isinstance(clip, bool) or not isinstance(clip, int) or not MIN_CLIP_SECONDS <= clip <= MAX_CLIP_SECONDS:
        raise ValueError(f"'clip_seconds' must be a whole number of seconds from {MIN_CLIP_SECONDS} to {MAX_CLIP_SECONDS}")
    if "sheet" in data:
        validate_sheet(data["sheet"])
    library = data.get("library", {})
    if not isinstance(library, dict) or not all(
            isinstance(k, str) and k.strip() and isinstance(v, str) and v.strip() for k, v in library.items()):
        raise ValueError("'library' must map each character's name to its library character id")
    if len({character_slug(k) for k in library}) != len(library):
        raise ValueError("'library' has two names that differ only in punctuation or case")
    if data.get("look") == "slides" and len(library) != 1:
        raise ValueError("A 'slides' video needs exactly one character in 'library': the presenter in the bubble")
    seen = set()
    for scene in data["scenes"]:
        if not isinstance(scene, dict):
            raise ValueError("Every scene must be an object")
        sid = scene.get("id")
        if not isinstance(sid, str) or not sid or not all(c.isalnum() or c in "_-" for c in sid):
            raise ValueError(f"Invalid scene id: {sid!r}")
        if sid in seen:
            raise ValueError(f"Duplicate scene id: {sid}")
        seen.add(sid)
        validate_scene(scene)
        chars = scene.get("characters")
        if chars is not None and (not isinstance(chars, list) or any(c not in library for c in chars)
                                  or len(set(chars)) != len(chars)):
            raise ValueError(f"Scene {sid}: 'characters' must list names from 'library' (each once)")
    if any(uses_style(scene) for scene in data["scenes"]) and not data.get("style", "").strip():
        raise ValueError("Manifest needs a nonempty 'style' unless every frame and every video prompt is your own")
    data.setdefault("style", "")
    return data


def clip_seconds(data: dict) -> int:
    """Length of every clip in the project: a shot is two of them. The AI line lengths, the render, the voices
    and the final cut all follow this one value."""
    return data.get("clip_seconds", DEFAULT_CLIP_SECONDS)


def selected_scenes(data: dict, ids: list[str]) -> list[dict]:
    scenes = data["scenes"]
    unknown = set(ids) - {scene["id"] for scene in scenes}
    if unknown:
        raise ValueError(f"Unknown scene IDs: {', '.join(sorted(unknown))}")
    return [scene for scene in scenes if not ids or scene["id"] in ids]


def output_dir(args: argparse.Namespace) -> Path:
    return args.output_dir or ROOT / "_storage/h3_three_frame_runs" / args.manifest.stem


def frame_path(out: Path, sid: str, phase: str) -> Path:
    return out / "images" / f"{sid}_{phase}.png"


def sheet_path(out: Path) -> Path:
    return out / "images" / "style_sheet.png"


def character_slug(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name.strip().lower()).strip("_") or "character"


def character_path(out: Path, name: str) -> Path:
    """The library photograph of a character, copied into the project when it was saved."""
    return out / "characters" / f"{character_slug(name)}.png"


def scene_characters(data: dict, scene: dict) -> list[str]:
    """Library characters on screen in this scene's frames: the scene's own `characters`, else its
    speaking character. Empty for a project without a library, which then works exactly as before."""
    library = data.get("library") or {}
    if not library:
        return []
    names = scene.get("characters")
    if names is None and data.get("look") == "slides":
        names = list(library)          # the presenter is in the bubble of every slide
    elif names is None:
        names = [scene["voice"]] if is_speaking(scene) and scene.get("voice") in library else []
    return list(names)


def start_references(out: Path, data: dict, scene: dict) -> list[Path]:
    """Images attached to a scene's start frame: the style sheet (or --style-reference), then each
    on-screen library character's photograph, in the order the prompt numbers them. A slide whose presenter
    is pasted in afterwards has no photograph attached: the model draws no one."""
    if pasted_presenter(data, scene):
        return []
    return [character_path(out, name) for name in scene_characters(data, scene)]


def anchor_scene(data: dict) -> dict | None:
    """The scene whose start frame fixes where the presenter sits: the first slide of a presentation.
    Every other slide's start frame is given it as a reference so the bubble never drifts between slides."""
    if data.get("look") == "slides" and data.get("library") and data.get("scenes"):
        return data["scenes"][0]
    return None


def pasted_presenter(data: dict, scene: dict) -> bool:
    """True for every slide after the first: its start frame is drawn WITHOUT the presenter and the first
    slide's bubble is pasted in, so the presenter sits in exactly the same place on every slide."""
    anchor = anchor_scene(data)
    return anchor is not None and anchor["id"] != scene["id"]


def find_presenter_bubble(frame: Image.Image) -> tuple[int, int, int, int]:
    """Box (left, top, right, bottom) of the round presenter bubble in the bottom-right corner of a frame.
    The bubble is the roughly square, roughly circular blob that differs from the frame's background (read
    from its very corner) and is separate from the slide content."""
    rgb = np.asarray(frame.convert("RGB")).astype(int)
    height, width = rgb.shape[:2]
    differs = np.abs(rgb - rgb[-1, -1]).max(axis=2) > 24
    step = 4
    x0, y0 = int(width * 0.6), int(height * 0.55)
    small = differs[y0:, x0:]
    small = small[:small.shape[0] // step * step, :small.shape[1] // step * step]
    small = small.reshape(small.shape[0] // step, step, small.shape[1] // step, step).any(axis=(1, 3))
    grown = small.copy()                                   # close hairline gaps in the thin border
    grown[1:] |= small[:-1]; grown[:-1] |= small[1:]; grown[:, 1:] |= small[:, :-1]; grown[:, :-1] |= small[:, 1:]
    seen = np.zeros_like(grown)
    best, best_area = None, 0
    for sy, sx in zip(*np.nonzero(grown)):
        if seen[sy, sx]:
            continue
        stack, cells = [(sy, sx)], []
        seen[sy, sx] = True
        while stack:
            y, x = stack.pop()
            cells.append((y, x))
            for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= ny < grown.shape[0] and 0 <= nx < grown.shape[1] and grown[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        ys, xs = zip(*cells)
        w, h = (max(xs) - min(xs) + 1) * step, (max(ys) - min(ys) + 1) * step
        if 0.85 <= w / h <= 1.18 and 0.08 * height <= h <= 0.35 * height and len(cells) > best_area:
            best_area = len(cells)
            best = (x0 + min(xs) * step, y0 + min(ys) * step, x0 + (max(xs) + 1) * step, y0 + (max(ys) + 1) * step)
    if best is None:
        raise ValueError("no round presenter bubble found in the bottom-right corner of the first slide")
    left, top, right, bottom = best                         # tighten to the exact pixels of the circle
    window = differs[max(top - step, 0):bottom + step, max(left - step, 0):right + step]
    ys, xs = np.nonzero(window)
    left, top = max(left - step, 0), max(top - step, 0)
    return left + int(xs.min()), top + int(ys.min()), left + int(xs.max()) + 1, top + int(ys.max()) + 1


def paste_presenter_bubble(anchor_frame: Path, target: Path) -> None:
    """Cut the round bubble out of the first slide's start frame and place it, at the same size and
    position, on `target` (a slide drawn without the presenter), overwriting the file."""
    with Image.open(anchor_frame) as src, Image.open(target) as dst:
        src, dst = src.convert("RGB"), dst.convert("RGBA")
        if src.size != dst.size:
            raise ValueError(f"{target.name} is {dst.size} but the first slide is {src.size}")
        box = find_presenter_bubble(src)
        w, h = box[2] - box[0], box[3] - box[1]
        scale = 4                                           # supersample so the circle's edge is smooth
        mask = Image.new("L", (w * scale, h * scale), 0)
        ImageDraw.Draw(mask).ellipse((0, 0, w * scale - 1, h * scale - 1), fill=255)
        bubble = src.crop(box).convert("RGBA")
        bubble.putalpha(mask.resize((w, h), Image.LANCZOS))
        dst.alpha_composite(bubble, box[:2])
        dst.convert("RGB").save(target)


def clip_path(out: Path, sid: str, phase: str) -> Path:
    return out / "clips" / f"{sid}_{phase}.webm"


SHEET_RULES = LOOK_TEXT["illustrated"]["sheet_rules"]


def sheet_prompt(data: dict) -> str:
    sheet = data["sheet"]
    look = look_text(data)
    parts = [f"{look['sheet_intro']}Style: {data['style'].strip()}"]
    if (sheet.get("palette") or "").strip():
        parts.append("Palette: show the colors as a row of plain color swatches with no text. "
                     f"{sheet['palette'].strip()}")
    for field, title in look["sheet_items"]:
        if sheet.get(field):
            parts.append(f"{title}: " + "; ".join(i.strip() for i in sheet[field]) + ".")
    if data.get("library"):
        parts.append("This page contains NO people at all: no faces, heads, hands, bodies or mannequins. The people of "
                     "this video are real photographs added later; the page only shows the palette, props and settings.")
    parts.append(look['sheet_rules'])
    return "\n".join(parts)


def people_clause(names: list[str], first_image: int) -> str:
    """Tells the image model which attached photographs are real people to be kept exactly."""
    if not names:
        return ""
    return "".join(
        f"Image {first_image + i} is a real photograph of {name}. Keep {name}'s face, skin tone, hair, build and "
        f"clothes EXACTLY as in that photograph: do not change, restyle, beautify or redraw {name}; only the pose, "
        "framing and lighting change to fit the scene. " for i, name in enumerate(names))


def image_prompt(data: dict, scene: dict, phase: str) -> str:
    style = data["style"].strip()
    description = scene[phase].strip()
    look = look_text(data)
    ART_RULES = look["art_rules"]
    people = scene_characters(data, scene)
    if phase == "start" and pasted_presenter(data, scene):
        people, ART_RULES = [], look["art_rules_no_presenter"]       # the presenter is pasted in afterwards
    keep = (" Every person keeps exactly the face, skin, hair, build and clothes they have in Image 1."
            if people else "")
    if phase == "start" and "sheet" in data:
        return (
            f"Create the opening frame of a new {look['scene_noun']}. "
            f"Image 1 is the project's style and asset reference page"
            f"{' (it contains no people)' if data.get('library') else ''}. "
            f"Use its {look['start_reuse_library'] if data.get('library') else look['start_reuse']} "
            "so this frame belongs to the same set. Reuse only the items the scene needs. "
            "Do NOT copy the page's grid, swatches or arrangement. "
            f"{people_clause(people, 2)}"
            f"Style: {style}\nScene: {description}\n{ART_RULES}"
        )
    if phase == "start" and people:
        return (
            f"Create the opening frame of a new {look['scene_noun']}. "
            f"{people_clause(people, 1)}"
            f"Style: {style}\nScene: {description}\n{ART_RULES}"
        )
    if phase == "start":
        return (
            f"Create the opening frame of a new {look['scene_noun']}. "
            "If Image 1 is supplied, use it for STYLE ONLY; do not reuse its "
            "subject, objects, characters or layout. "
            f"Style: {style}\nScene: {description}\n{ART_RULES}"
        )
    if phase == "middle":
        return (
            "Image 1 is the approved opening frame and the edit target. "
            f"Create its middle action state.{keep}{look['edit_keep']} Style: {style}\n"
            f"Visible change: {description}\nMotion leading here: {scene['motion_a']}\n{ART_RULES}"
        )
    return (
        "Image 1 is the approved middle frame and the edit target. "
        f"Create the closing action state, continuing from it.{keep}{look['edit_keep']} "
        f"Style: {style}\n"
        f"Visible change: {description}\nMotion leading here: {scene['motion_b']}\n{ART_RULES}"
    )


def edit_prompt(data: dict, scene: dict, instruction: str) -> str:
    """Change one thing in an existing start frame: the picture is attached as Image 1 and everything else must stay."""
    look = look_text(data)
    people = scene_characters(data, scene)
    art = look["art_rules_no_presenter"] if pasted_presenter(data, scene) else look["art_rules"]
    keep = (" Every person keeps exactly the face, skin, hair, build and clothes they have in Image 1."
            if people and not pasted_presenter(data, scene) else "")
    if pasted_presenter(data, scene):
        keep += " The round presenter bubble in the bottom-right corner stays exactly as it is: do not touch it."
    return ("Image 1 is the approved frame and the edit target. Change ONLY what is asked below; everything else stays "
            f"exactly as in Image 1: the same composition, characters, background and style.{keep}{look['edit_keep']} "
            f"Style: {data['style'].strip()}\nRequested change: {instruction.strip()}\n{art}")


# Who draws the frames. "gpt": every frame on the OpenAI image API. "gpt_minimax": start frames (and the sheet) on the
# OpenAI API, the middle and end frames, which are edits of the frame before, on MiniMax H3-Image in ComfyUI.
FRAME_ENGINES = ("gpt", "gpt_minimax")
MINIMAX_PHASES = ("middle", "end")
MINIMAX_KEEP = ("Keep everything else exactly the same: the same characters, faces, clothing, line weight, palette, "
                "background and composition.")


def minimax_prompt_path(out: Path, sid: str, phase: str) -> Path:
    return out / "minimax_prompts" / f"{sid}_{phase}.txt"


def saved_minimax_prompt(out: Path, sid: str, phase: str) -> str | None:
    """The prompt MiniMax was last given for this frame (or the one written for it to see), if there is one."""
    path = minimax_prompt_path(out, sid, phase)
    return path.read_text(encoding="utf-8") if path.is_file() else None


class MinimaxFrames:
    """Draws a frame as an edit of the frame before it on MiniMax H3-Image (h3_image_studio, on a ComfyUI server).
    The prompt it is given is written first (`write_prompt`) so it can be shown, kept and changed, then used as it is."""

    def __init__(self, engine, megapixels: float, seed: int, enhance: bool, steps: int, cfg: float):
        self.engine, self.megapixels, self.seed, self.enhance = engine, megapixels, seed, enhance
        self.steps, self.cfg = steps, cfg

    @staticmethod
    def _source(source: Path, target: Path) -> bytes:
        if not source.is_file():
            raise FileNotFoundError(f"Missing reference image for {target.name}: {source}")
        return source.read_bytes()

    def write_prompt(self, instruction: str, source: Path, target: Path) -> str:
        """What MiniMax will be given: the prompt writer's rewrite of `instruction` after looking at `source`
        (every character, object and background tagged), or `instruction` itself when the writer is off."""
        picture = self._source(source, target)
        return self.engine.edit_prompt(picture, instruction) if self.enhance else instruction

    def draw(self, prompt: str, source: Path, target: Path) -> None:
        picture = self._source(source, target)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.engine.edit(picture, prompt, megapixels=self.megapixels, seed=self.seed,
                                            steps=self.steps, cfg=self.cfg))
        print(f"Saved {target}")


def make_minimax_frames(megapixels: float = 4, seed: int = 900, enhance: bool = True, steps: int | None = None,
                        cfg: float | None = None) -> MinimaxFrames:
    """steps / cfg left out: the model's official 6 steps at CFG 1.0 (h3_image_studio.config)."""
    sys.path.insert(0, str(ROOT))
    from h3_image_studio import config
    from h3_image_studio.comfy import ComfyClient
    from h3_image_studio.engine import Engine
    comfy = ComfyClient(config.COMFY_URL)
    if not comfy.is_up():
        raise RuntimeError(f"MiniMax H3-Image: ComfyUI is not reachable at {config.COMFY_URL} (set H3_COMFY_URL)")
    return MinimaxFrames(Engine(comfy), megapixels, seed, enhance,
                         config.DEFAULT_STEPS if steps is None else steps, config.DEFAULT_CFG if cfg is None else cfg)


def edit_instruction(data: dict, scene: dict, phase: str) -> str:
    """What changes in a middle/end frame, as one edit instruction. The picture itself is attached, so unlike
    image_prompt this does not describe it again or number it."""
    motion = scene["motion_a" if phase == "middle" else "motion_b"]
    return (f"{scene[phase].strip()} The motion leading here: {motion.strip()} {MINIMAX_KEEP} "
            f"Style: {data['style'].strip()}")


def make_image_client():
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Install the OpenAI Python package: python -m pip install openai") from exc
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    api_key = os.getenv("HEYHI_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Set HEYHI_OPENAI_API_KEY or OPENAI_API_KEY in the environment")
    return OpenAI(api_key=api_key)


def call_image_api(client, args: argparse.Namespace, prompt: str, references: list[Path], target: Path,
                   out: Path) -> None:
    """One image call: text-to-image without references, an edit with them. Saves `target`
    and records what the call cost in `out`/cost_log.jsonl (one set of records per image, named by its file)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if not references:
        result = client.images.generate(
            model=args.image_model, prompt=prompt, size=args.image_size, quality=args.image_quality)
    else:
        missing = [ref for ref in references if not ref.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing reference image for {target.name}: {missing}")
        from contextlib import ExitStack
        with ExitStack() as stack:
            files = [stack.enter_context(ref.open("rb")) for ref in references]
            result = client.images.edit(
                model=args.image_model, image=files, prompt=prompt,
                size=args.image_size, quality=args.image_quality)
    encoded = result.data[0].b64_json if result.data else None
    if not encoded:
        raise RuntimeError(f"Image API returned no image for {target.name}")
    target.write_bytes(base64.b64decode(encoded))
    sys.path.insert(0, str(ROOT))
    from app.costs import image_usage_from_response, record_image_usage
    usage = image_usage_from_response(result)
    if any(usage.values()):
        record_image_usage(out, layer="L4", provider="openai", model=args.image_model, usage=usage,
                           asset=target.name, quality=args.image_quality, size=args.image_size)
    else:
        print(f"Note: the image API reported no usage for {target.name}; its cost is not recorded")
    print(f"Saved {target}")


def generate_sheet(args: argparse.Namespace, data: dict, out: Path, client=None) -> None:
    """Stage 1 of the sheet workflow: one reference page (palette, characters, props)
    that every scene's start frame is then generated from. Review it before `frames`."""
    if "sheet" not in data:
        raise ValueError("Manifest has no 'sheet' section")
    target = sheet_path(out)
    if target.exists():
        print(f"Keeping approved style sheet: {target}")
        return
    print(f"Image plan: style sheet -> {target}")
    if not args.execute:
        print("Preview only. Add --execute to call the image API.")
        return
    call_image_api(client or make_image_client(), args, sheet_prompt(data), [], target, out)


def generate_scene_frames(client, args: argparse.Namespace, data: dict, scene: dict, out: Path,
                          minimax: MinimaxFrames | None = None) -> None:
    """One scene's frames. They form a chain (middle edits start, end edits middle)
    so a scene is sequential inside; different scenes do not depend on each other."""
    sid = scene["id"]
    for phase in scene_frames(scene):
        if getattr(args, "phase", None) not in (None, phase):
            continue
        target = frame_path(out, sid, phase)
        if target.exists():
            print(f"Keeping approved frame: {target}")
            continue
        if phase in uploaded(scene):
            raise FileNotFoundError(f"{sid} {phase} is marked as yours but is missing: upload it to {target}")
        written = getattr(args, "prompt", None)       # your own wording for the one frame --phase names
        if getattr(args, "edit_from", None):          # change the picture you have instead of drawing a new one
            call_image_api(client, args, edit_prompt(data, scene, written), [args.edit_from], target, out)
            if pasted_presenter(data, scene):         # the bubble is code's, not the model's: put the first slide's back
                paste_presenter_bubble(frame_path(out, anchor_scene(data)["id"], "start"), target)
            continue
        if minimax is not None and phase in MINIMAX_PHASES:
            source = frame_path(out, sid, "start" if phase == "middle" else "middle")
            # your wording for a MiniMax frame is its finished prompt: it is used as it is, not written again
            prompt = written or minimax.write_prompt(edit_instruction(data, scene, phase), source, target)
            minimax.draw(prompt, source, target)
            path = minimax_prompt_path(out, sid, phase)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(prompt, encoding="utf-8")
            continue
        references = (
            ([sheet_path(out)] if "sheet" in data else [args.style_reference] if args.style_reference else [])
            + start_references(out, data, scene)
            if phase == "start" else
            [frame_path(out, sid, "start")] if phase == "middle" else
            [frame_path(out, sid, "middle")]
        )
        call_image_api(client, args, written or image_prompt(data, scene, phase), references, target, out)
        if phase == "start" and pasted_presenter(data, scene):
            paste_presenter_bubble(frame_path(out, anchor_scene(data)["id"], "start"), target)


def generate_frames(args: argparse.Namespace, data: dict, scenes: list[dict], out: Path, client=None,
                    minimax: MinimaxFrames | None = None) -> None:
    sheet = "sheet" in data
    if getattr(args, "prompt", None) and not (getattr(args, "phase", None) and len(scenes) == 1):
        raise ValueError("--prompt replaces the prompt of one frame: give it one --scene and a --phase")
    if getattr(args, "edit_from", None):
        if not (getattr(args, "prompt", None) and getattr(args, "phase", None) == "start" and len(scenes) == 1):
            raise ValueError("--edit-from edits one start frame: give it one --scene, --phase start and --prompt (the change)")
        if not args.edit_from.is_file():
            raise FileNotFoundError(args.edit_from)
    if sheet and args.style_reference:
        raise ValueError("--style-reference cannot be combined with a manifest 'sheet'")
    if args.style_reference and not args.style_reference.is_file():
        raise FileNotFoundError(args.style_reference)
    if args.style_reference and data.get("library"):
        raise ValueError("--style-reference cannot be combined with a manifest 'library'")
    pending, awaiting = [], []
    for scene in scenes:
        sid = scene["id"]
        missing = [p for p in scene_frames(scene) if not frame_path(out, sid, p).exists()
                   and getattr(args, "phase", None) in (None, p)]
        for phase in missing:
            if phase in uploaded(scene):
                awaiting.append(f"{sid} {phase}")
                print(f"Waiting for your upload: {sid} {phase} -> {frame_path(out, sid, phase)}")
            else:
                print(f"Image plan: {sid} {phase} -> {frame_path(out, sid, phase)}")
        if any(p not in uploaded(scene) for p in missing):
            pending.append(scene)
    if awaiting and args.execute:
        raise FileNotFoundError(f"Frames you said you would provide are missing: {', '.join(awaiting)}")
    if not pending:
        print("All selected frames already exist; no image API calls needed.")
        return
    photos = sorted({p for sc in pending if not frame_path(out, sc["id"], "start").exists()
                     and "start" not in uploaded(sc) for p in start_references(out, data, sc) if not p.is_file()})
    if photos and args.execute:
        raise FileNotFoundError("Character photographs missing (save the project again to copy them from the "
                                f"library): {', '.join(str(p) for p in photos)}")
    needs_sheet = sheet and any(
        "start" not in uploaded(sc) and not frame_path(out, sc["id"], "start").exists() for sc in pending)
    if needs_sheet and not sheet_path(out).is_file():
        message = f"Style sheet missing: run the 'sheet' stage and approve {sheet_path(out)} first"
        if args.execute:
            raise FileNotFoundError(message)
        print(f"Note: {message}.")
    if not args.execute:
        print("Preview only. Add --execute to call the image API.")
        return
    client = client or make_image_client()
    failures: list[tuple[str, Exception]] = []
    anchor = anchor_scene(data)
    if anchor is not None and not frame_path(out, anchor["id"], "start").exists() \
            and "start" not in uploaded(anchor):
        # The other slides copy the presenter's place from this frame, so it is made first, alone.
        print(f"Generating the anchor slide {anchor['id']} first: every other slide copies the presenter's place from it")
        generate_scene_frames(client, args, data, anchor, out, minimax)
        pending = [sc for sc in pending if sc["id"] != anchor["id"]]
    if anchor is not None and pending and not frame_path(out, anchor["id"], "start").is_file():
        raise FileNotFoundError(f"The first slide's start frame is the presenter's position reference for the "
                                f"others: provide {frame_path(out, anchor['id'], 'start')} first")
    workers = max(1, min(args.workers, len(pending) or 1))
    print(f"Generating {len(pending)} scene(s), {workers} at a time")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(generate_scene_frames, client, args, data, scene, out, minimax): scene["id"]
                   for scene in pending}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:          # keep the other scenes' paid frames
                failures.append((futures[future], exc))
    if failures:
        detail = "; ".join(f"{sid}: {exc}" for sid, exc in sorted(failures, key=lambda f: f[0]))
        raise RuntimeError(f"{len(failures)} scene(s) failed (finished frames were kept; rerun to resume): {detail}")


def review_frames(data: dict, out: Path) -> None:
    cards = []
    if "sheet" in data:
        sheet = sheet_path(out)
        cards.append(
            '<section><h2>Style sheet</h2>' + (
                f'<a href="images/{escape(sheet.name)}"><img src="images/{escape(sheet.name)}" '
                'alt="style sheet" style="width:100%"></a>' if sheet.is_file()
                else '<p>Not generated yet: run the sheet stage.</p>') + '</section>')
    for scene in data["scenes"]:
        sid = scene["id"]
        images = []
        for phase in scene_frames(scene):
            path = frame_path(out, sid, phase)
            src = f"images/{escape(path.name)}"
            images.append(
                f'<figure><a href="{src}"><img src="{src}" alt="{escape(sid)} {phase}"></a>'
                f'<figcaption>{phase.title()}</figcaption></figure>'
                if path.is_file() else f"<figure>Missing {phase}: {escape(path.name)}</figure>"
            )
        cards.append(
            f'<section><h2>{escape(sid)} — {escape(scene.get("title", sid))}</h2>'
            f'<div class="frames">{"".join(images)}</div>'
            + "".join(f'<p><b>Video prompt {phase.upper()}:</b> {escape(video_prompt(data, scene, phase))}</p>'
                      for phase, _, _ in scene_halves(scene)) + '</section>'
        )
    html = (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<title>H3 three-frame review</title><style>'
        'body{font:16px Arial,sans-serif;background:#eee;margin:24px;color:#222}'
        'section{background:white;margin:0 0 24px;padding:18px;border-radius:8px}'
        '.frames{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px}'
        'figure{margin:0}img{width:100%;aspect-ratio:16/9;object-fit:contain;background:#fafafa}'
        'figcaption{text-align:center;font-weight:bold;padding:8px}'
        '</style><h1>Start → middle → end</h1>' + "".join(cards) + '</html>'
    )
    out.mkdir(parents=True, exist_ok=True)
    target = out / "review.html"
    target.write_text(html, encoding="utf-8")
    print(target)


def is_speaking(scene: dict) -> bool:
    """A character on screen says the scene's lines (H3 lip-syncs them; the voice step re-voices them)."""
    return scene.get("kind") == "speaking"


def spoken_line(scene: dict, phase: str) -> str:
    return (scene.get(f"line_{phase}") or "").strip()


def voice_path(out: Path, sid: str, phase: str) -> Path:
    return out / "voice" / f"{sid}_{phase}.wav"


def sfx_path(out: Path, sid: str, phase: str) -> Path:
    """The finished effects track of a half: ambience and one-offs mixed, exactly one clip long."""
    return out / "sfx" / f"{sid}_{phase}.wav"


def sfx_plan_path(out: Path, sid: str, phase: str) -> Path:
    """What the vision model decided for a half ({ambience, effects, dropped}); kept so a clip is watched once."""
    return out / "sfx" / f"{sid}_{phase}.plan.json"


def sfx_plan(out: Path, sid: str, phase: str) -> dict | None:
    path = sfx_plan_path(out, sid, phase)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None                                  # a damaged plan is looked at again


def sfx_has_sound(plan: dict) -> bool:
    return bool(plan["ambience"] or plan["effects"])


def speaking_halves(scene: dict) -> list[str]:
    return [phase for phase, _, _ in scene_halves(scene) if is_speaking(scene)]


def narration_path(out: Path, sid: str, phase: str) -> Path:
    return out / "narration" / f"{sid}_{phase}.wav"


def narrated_halves(scene: dict) -> list[str]:
    """Halves the narrator voices: every half of a shot where no character speaks on screen
    (that shot's line_a / line_b, spoken by the narrator)."""
    return [] if is_speaking(scene) else [phase for phase, _, _ in scene_halves(scene)]


def audio_path(out: Path, scene: dict, phase: str) -> Path:
    """The finished audio laid over this half: the character's converted voice or the narration."""
    return voice_path(out, scene["id"], phase) if is_speaking(scene) else narration_path(out, scene["id"], phase)


def speaking_prompt(data: dict, scene: dict, phase: str) -> str:
    """The prompt for a half in which a character speaks, in the form H3's speech tag expects
    (the same one the PDF review flow uses): the action, a locked camera, and the line inside
    <d> tags. Proven on the GPU box: the line is spoken word for word, the mouth moves, and the
    clip still lands on the last frame."""
    line = spoken_line(scene, phase).replace('"', "'")
    if not line:
        raise ValueError(f"Scene {scene['id']} is speaking but has no line_{phase}: write its lines first")
    speaker = (scene.get("voice") or "").strip()
    if not speaker or speaker == NARRATOR:
        raise ValueError(f"Scene {scene['id']} is speaking but has no speaking character in 'voice'")
    sys.path.insert(0, str(ROOT))
    from app.utils.presenter_prompt import language_name
    language = language_name(data.get("language"))
    tag = "en" if language == "English" else language
    motion = scene["motion_a" if phase == "a" else "motion_b"]
    to = "to the person they are facing" if data.get("format") == "dialogue" else "to camera"
    return (
        f"integrated_multimodal_description: [Shot 1] {look_text(data)['take_noun']} starting from the first frame "
        f"and ending on the last frame. {motion} The camera is locked and static. "
        f"{look_text(data)['speak_keep']} (S1) {speaker} speaks {to} in calm, measured, clear {language} with "
        f"natural lip-sync and small facial movements: <d>[{tag}] {line}</d> After the line ends, the lips stay "
        f"closed.\n\noverall_soundscape: Quiet, clean room tone.\n\nnon_diegetic_music: N/A"
    )


def video_prompt(data: dict, scene: dict, phase: str) -> str:
    custom = scene.get(f"video_prompt_{phase}")
    if custom:
        return custom.strip()          # your own prompt, sent exactly as written
    if is_speaking(scene):
        return speaking_prompt(data, scene, phase)
    motion = scene["motion_a" if phase == "a" else "motion_b"]
    return (
        "subject_definitions:\n<Picture 1> is the supplied opening frame. "
        "<Picture 2> is the supplied closing frame.\n\nsummary:\n"
        f"{look_text(data)['video_noun']}"
        f"Style: {data['style']} Visible action: {motion} "
        "Move the scene's objects or characters clearly throughout the shot; do not "
        "only pan or zoom a static image. Move smoothly from Picture 1 to Picture 2. "
        f"{look_text(data)['video_keep']}No duplicate objects, invented text, "
        "letters, numbers, captions, logos, flicker or sudden cuts."
    )


def _rendered(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _duration(seconds: float) -> str:
    seconds = int(round(seconds))
    return f"{seconds // 3600}h {seconds % 3600 // 60:02d}m" if seconds >= 3600 else f"{seconds // 60}m {seconds % 60:02d}s"


def progress_line(done: int, total: int, elapsed: float) -> str:
    """e.g. 'Progress 3/15 clips | elapsed 14m 02s | about 56m 08s left (4m 41s per clip)'."""
    per_clip = elapsed / done
    return (f"Progress {done}/{total} clips | elapsed {_duration(elapsed)} | "
            f"about {_duration(per_clip * (total - done))} left ({_duration(per_clip)} per clip)")


def _status_printer(every_s: float = 30.0):
    """A client callback that prints the job status at most once per `every_s` seconds."""
    last = [-every_s]

    def report(status: str, elapsed: float) -> None:
        if elapsed - last[0] >= every_s:
            last[0] = elapsed
            print(f"    ... {status}, {_duration(elapsed)} so far", flush=True)
    return report


def render_video(args: argparse.Namespace, data: dict, scenes: list[dict], out: Path) -> None:
    """Render two FL2VA clips per scene. With a server URL (--server-url or the
    MINIMAX_H3_FL2VA_URL / MINIMAX_H3_URL env var) the clips come from the running
    sd-server over HTTP; without one, the local sd-cli runner is used (GPU box only)."""
    if not 4 <= args.seconds <= 15:
        raise ValueError("--seconds must be between 4 and 15")
    server_url = args.server_url or server_url_from_env()
    if server_url is None and not args.runner.is_file():
        raise FileNotFoundError(
            f"No MiniMax server configured (set MINIMAX_H3_FL2VA_URL) and runner missing: {args.runner}")
    client = None
    resolution, steps = args.resolution or DEFAULT_RESOLUTION, args.steps or DEFAULT_STEPS
    total = sum(1 for scene in scenes for phase, _, _ in scene_halves(scene)
                if not _rendered(clip_path(out, scene["id"], phase)))
    done, began = 0, time.monotonic()
    for scene in scenes:
        sid = scene["id"]
        for phase, first, last in scene_halves(scene):
            output = clip_path(out, sid, phase)
            if _rendered(output):
                print(f"Keeping rendered clip: {output}")
                continue
            start_image, end_image = frame_path(out, sid, first), frame_path(out, sid, last)
            if not start_image.is_file() or not end_image.is_file():
                raise FileNotFoundError(f"Missing approved frames for {sid} {phase}")
            prompt = video_prompt(data, scene, phase)
            prompt_file = out / "prompts" / f"{sid}_{phase}.txt"
            prompt_file.parent.mkdir(parents=True, exist_ok=True)
            prompt_file.write_text(prompt, encoding="utf-8")
            seed = args.seed + data["scenes"].index(scene) * 2 + (phase == "b")
            if server_url:
                print(f"[{done + 1}/{total}] {sid} {phase}: {start_image.name} -> {end_image.name} via {server_url} "
                      f"({args.seconds:g}s, {resolution} resolution, steps {steps}, seed {seed})")
                if args.execute:
                    if client is None:
                        client = h3_client(server_url, steps, resolution)
                    result = client.generate(
                        prompt, [], first_frame=start_image, last_frame=end_image,
                        duration=round(args.seconds), seed=seed, on_status=_status_printer())
                    output.parent.mkdir(parents=True, exist_ok=True)
                    partial = output.with_name(output.name + ".part")
                    partial.write_bytes(result["webm_bytes"])
                    os.replace(partial, output)          # a cut mid-write must never leave a half clip that counts as rendered
                    done += 1
                    print(f"Saved {output} ({result['generation_seconds']}s on the server)")
                    print(progress_line(done, total, time.monotonic() - began), flush=True)
                continue
            partial = output.with_name(output.name + ".part")
            command = [
                sys.executable, str(args.runner), "--mode", "fl2va",
                "--diffusion-model", str(args.model), "--lora", str(args.lora),
                "--first-frame", str(start_image), "--last-frame", str(end_image),
                "--prompt-file", str(prompt_file), "--seconds", str(args.seconds),
                "--steps", str(args.steps or LOCAL_STEPS), "--seed", str(seed),
                "--backend", args.backend, "--max-vram", args.max_vram,
                "--output", str(partial),
            ]
            print(f"[{done + 1}/{total}] {shlex.join(command)}")
            if args.execute:
                output.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(command + ["--run"], check=True)
                os.replace(partial, output)              # same rule: only a finished clip gets the real name
                done += 1
                print(progress_line(done, total, time.monotonic() - began), flush=True)
    if not args.execute:
        print("Preview only. Add --execute to render.")


def make_sts_client():
    sys.path.insert(0, str(ROOT))
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    from app.clients.sts_elevenlabs_client import ElevenLabsSTSClient, STSError
    try:
        return ElevenLabsSTSClient()
    except STSError as exc:
        raise RuntimeError(str(exc)) from exc


def voice_clips(args: argparse.Namespace, data: dict, scenes: list[dict], out: Path, sts=None) -> None:
    """Give every speaking half its character's voice, keeping H3's own timing.

    H3 speaks the line and lip-syncs it, in whatever voice it likes. For each speaking clip:
    take its audio, mute the stray fragment H3 sometimes emits before the line, convert it with
    ElevenLabs speech-to-speech into the character's voice (timing, emotion and pronunciation are
    kept, so the lips still match), and save it as voice/<scene>_<half>.wav, exactly --clip-seconds
    long. The video is never trimmed here, so every clip still ends on its approved last frame.
    Assemble lays these over the clips. Existing voice files are kept (resumable)."""
    sys.path.insert(0, str(ROOT))
    from app.utils.ffmpeg_utils import extract_audio, mute_leading_blip, run_ffmpeg
    voices = data.get("voices") or {}
    todo = [(scene, phase) for scene in scenes for phase in speaking_halves(scene)]
    missing = sorted({scene["voice"] for scene, _ in todo if not voices.get(scene["voice"])})
    if missing:
        raise ValueError("No ElevenLabs voice chosen for: " + ", ".join(missing))
    for scene, phase in todo:
        if not spoken_line(scene, phase):
            raise ValueError(f"Scene {scene['id']} is speaking but has no line_{phase}")
    pending = [(sc, ph) for sc, ph in todo if not _rendered(voice_path(out, sc["id"], ph))]
    for scene, phase in pending:
        clip = clip_path(out, scene["id"], phase)
        print(f"Voice plan: {scene['id']} {phase}: {scene['voice']} ({voices[scene['voice']]}) <- {clip.name}")
        if args.execute and not clip.is_file():
            raise FileNotFoundError(f"Render the clip first: {clip}")
    if not todo:
        print("No speaking scenes selected.")
        return
    if not pending:
        print("All selected voices already exist; no ElevenLabs calls needed.")
        return
    if not args.execute:
        print("Preview only. Add --execute to convert the voices.")
        return
    import tempfile
    sts = sts or make_sts_client()
    for scene, phase in pending:
        target = voice_path(out, scene["id"], phase)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            raw, clean, converted = (Path(tmp) / n for n in ("raw.wav", "clean.wav", "converted.wav"))
            extract_audio(clip_path(out, scene["id"], phase), raw, sample_rate=24000)
            muted = mute_leading_blip(raw, clean)
            converted.write_bytes(sts.convert(clean, voices[scene["voice"]]))
            # exactly one timeline slot long: pad a short take with silence, cut a long one
            run_ffmpeg(["-i", converted, "-af", "apad", "-t", f"{args.clip_seconds:g}", "-ac", "1",
                        "-ar", "24000", target], expect=target, label="voice fit")
        note = f" (muted a {muted:.2f}s stray sound at the start)" if muted else ""
        print(f"Saved {target}{note}", flush=True)


BLIP_FLOOR_DB = -48.0              # quieter than this is not speech
BLIP_MAX_S = 0.25                  # a sound this short ...
BLIP_GAP_S = 0.12                  # ... after a gap this quiet is a stray click, not a word


def speech_span(path: Path) -> tuple[float, float]:
    """Seconds into a take where its first word starts and its last word ends. ElevenLabs sometimes adds a short
    click or a "t" after the line, a blip that comes back after a quiet gap; it is louder than the noise floor, so
    trimming silence leaves it in. Any short sound after a gap is therefore dropped as well."""
    import wave

    import numpy as np
    with wave.open(str(path)) as w:
        rate, channels = w.getframerate(), w.getnchannels()
        samples = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64) / 32768
    if channels > 1:
        samples = samples[: len(samples) // channels * channels].reshape(-1, channels).mean(axis=1)
    hop = max(1, rate // 100)                                    # 10 ms frames
    frames = samples[: len(samples) // hop * hop].reshape(-1, hop)
    loud = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9) > BLIP_FLOOR_DB
    runs, start = [], None                                       # [first frame, one past the last] of each sound
    for i, on in enumerate(list(loud) + [False]):
        if on and start is None:
            start = i
        elif not on and start is not None:
            runs.append([start, i])
            start = None
    merged = []
    for run in runs:                                             # sounds closer than the gap are one word group
        if merged and (run[0] - merged[-1][1]) * 0.01 < BLIP_GAP_S:
            merged[-1][1] = run[1]
        else:
            merged.append(run)
    while len(merged) > 1 and (merged[-1][1] - merged[-1][0]) * 0.01 < BLIP_MAX_S:
        merged.pop()
    return (merged[0][0] * 0.01, merged[-1][1] * 0.01) if merged else (0.0, len(samples) / rate)


def speech_end(path: Path) -> float:
    """Seconds into a take where its last word ends (see speech_span)."""
    return speech_span(path)[1]


def narrate_clips(args: argparse.Namespace, data: dict, scenes: list[dict], out: Path, tts=None) -> None:
    """Voice the narrator's lines: one ElevenLabs text-to-speech take per narrated half, in the
    narrator voice chosen for the project, saved as narration/<scene>_<half>.wav exactly --clip-seconds
    long so assemble can place it at its clip's start. Each take is given its neighbouring lines as
    context, so the separate takes sound like one continuous read. The line starts NARRATOR_LEAD into
    its clip and leaves NARRATOR_TAIL at the end; a take longer than that is sped up to fit (up to
    MAX_FIT); beyond that the line is too long and must be shortened.
    Existing narration files are kept (resumable)."""
    sys.path.insert(0, str(ROOT))
    from app.utils.ffmpeg_utils import get_duration, run_ffmpeg
    voice_id = (data.get("voices") or {}).get(NARRATOR)
    todo = [(scene, phase) for scene in scenes for phase in narrated_halves(scene)]
    if todo and not voice_id:
        raise ValueError("No narrator voice chosen: pick one in step 1")
    for scene, phase in todo:
        if not spoken_line(scene, phase):
            raise ValueError(f"Scene {scene['id']} has no line_{phase} for the narrator: write its lines first")
    # the whole narrator script in order, for neighbouring-line context
    script = [(sc["id"], ph) for sc in data["scenes"] for ph in narrated_halves(sc)]
    lines = {(sc["id"], ph): spoken_line(sc, ph) for sc in data["scenes"] for ph in narrated_halves(sc)}
    pending = [(sc, ph) for sc, ph in todo if not _rendered(narration_path(out, sc["id"], ph))]
    for scene, phase in pending:
        print(f"Narration plan: {scene['id']} {phase}: {lines[(scene['id'], phase)]}")
    if not todo:
        print("No narrated scenes selected.")
        return
    if not pending:
        print("All selected narration already exists; no ElevenLabs calls needed.")
        return
    if not args.execute:
        print("Preview only. Add --execute to generate the narration.")
        return
    import tempfile
    tts = tts or make_sts_client()
    for scene, phase in pending:
        key = (scene["id"], phase)
        at = script.index(key)
        before = lines[script[at - 1]] if at else None
        after = lines[script[at + 1]] if at + 1 < len(script) else None
        target = narration_path(out, scene["id"], phase)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            take, trimmed = Path(tmp) / "take.wav", Path(tmp) / "trimmed.wav"
            take.write_bytes(tts.speak(lines[key], voice_id, previous_text=before, next_text=after))
            # cut everything after the last word: ElevenLabs ends a take with a breath, room noise or a stray click
            run_ffmpeg(["-i", take, "-t", f"{speech_end(take) + 0.05:.3f}", trimmed], expect=trimmed, label="narration trim")
            length = get_duration(trimmed)
            room = args.clip_seconds - NARRATOR_LEAD - NARRATOR_TAIL
            tempo = max(length / room, 1.0)
            if tempo > MAX_FIT:
                raise ValueError(f"Scene {scene['id']} line_{phase} runs {length:.1f}s but only {room:.1f}s of its "
                                 f"{args.clip_seconds:g}s clip is free for speech: shorten the line "
                                 f"({len(lines[key].split())} words)")
            speed = f"atempo={tempo:.4f}," if tempo > 1.0 else ""
            fade_at = max(length / tempo - NARRATOR_FADE, 0.0)
            run_ffmpeg(["-i", trimmed, "-af", f"{speed}afade=t=out:st={fade_at:.3f}:d={NARRATOR_FADE},"
                        f"adelay={round(NARRATOR_LEAD * 1000)}:all=1,apad",
                        "-t", f"{args.clip_seconds:g}", "-ac", "1",
                        "-ar", "24000", target], expect=target, label="narration fit")
        note = f" (sped up {tempo:.2f}x to fit)" if tempo > 1.0 else ""
        print(f"Saved {target}{note}", flush=True)


SFX_PROVIDERS = ("stable_audio", "elevenlabs")   # who makes the sounds: Stable Audio Open on this GPU, or ElevenLabs (paid)


def make_sfx_client(provider: str, steps: int):
    sys.path.insert(0, str(ROOT))
    from app.clients.sfx_stable_audio_client import SfxError, StableAudioSfxClient
    try:
        if provider == "elevenlabs":
            from app.clients.sfx_elevenlabs_client import ElevenLabsSfxClient
            return ElevenLabsSfxClient()
        return StableAudioSfxClient(steps=steps)
    except SfxError as exc:
        raise RuntimeError(str(exc)) from exc


def make_clip_client():
    sys.path.insert(0, str(ROOT))
    from app.clients.sfx_clip_client import ClipError, OpenAISfxClipClient
    try:
        return OpenAISfxClipClient()
    except ClipError as exc:
        raise RuntimeError(str(exc)) from exc


def sound_start(path: Path) -> float | None:
    """Seconds into a 16-bit PCM wav where its sound starts: the first 10 ms frame louder than SFX_ONSET_DB and within
    30 dB of the loudest frame. A model never starts a "click" exactly at 0 s, so this is what is lined up with the
    moment on screen. None when the take is silent."""
    import wave

    import numpy as np
    with wave.open(str(path)) as w:
        rate, channels = w.getframerate(), w.getnchannels()
        samples = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64) / 32768
    if channels > 1:
        samples = samples[: len(samples) // channels * channels].reshape(-1, channels).mean(axis=1)
    hop = max(1, rate // 100)
    frames = samples[: len(samples) // hop * hop].reshape(-1, hop)
    if not len(frames):
        return None
    level = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)
    loud = np.nonzero((level > SFX_ONSET_DB) & (level > level.max() - 30))[0]
    return float(loud[0] * hop / rate) if len(loud) else None


def sfx_context(data: dict, scene: dict, phase: str) -> str:
    """What the sound designer is told besides the frames: the video's style and what the script meant to show (the
    frames decide; the script text is only a hint) and the line spoken over the clip, so it is never sounded twice."""
    motion = (scene.get("motion_a" if phase == "a" else "motion_b") or "").strip()
    line = spoken_line(scene, phase)
    parts = [f"Video style: {data['style'].strip()}", f"Kind of shot: {scene.get('kind', 'action')}"]
    if scene.get("title"):
        parts.append(f"Shot: {scene['title']}")
    if motion:
        parts.append(f"What the script meant this clip to show (the frames decide what is really there): {motion}")
    if line:
        parts.append(f"Spoken over this clip (never make a sound for these words): {line}")
    return "\n".join(parts)


def watch_clip(client, data: dict, scene: dict, phase: str, clip: Path, seconds: float) -> dict:
    """Decide the sound of one rendered clip. Software measures when things move in it (sfx_motion); the vision model
    is shown each movement up close and says what it is and what it would sound like. A slide with no movement is
    silent without asking the model anything."""
    import tempfile
    from app.clients import sfx_clip_client as designer
    from app.clients import sfx_motion as motion
    look = data.get("look", "illustrated")
    events = motion.find_events(clip, seconds)
    if look == "slides" and not events:
        return {"ambience": "", "effects": [], "dropped": ["no movement on the slide: nothing to sound"], "events": []}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        overview = motion.overview_frames(clip, seconds, folder)
        for number, event in enumerate(events):
            event["frames"] = motion.event_frames(clip, event, seconds, folder, number)
        answer = client.watch(overview, events, look, scene.get("kind", "action"), sfx_context(data, scene, phase), seconds)
        plan = designer.keep_trusted(answer, look, events, seconds, SFX_MIN_ROOM, SFX_MIN_GAP)
    plan["events"] = [{k: e[k] for k in ("start", "end", "strength")} for e in events]    # measured, kept to check the plan by
    return plan


def sfx_summary(plan: dict) -> str:
    parts = ([f"ambience \"{plan['ambience']}\""] if plan["ambience"] else []) + \
            [f"\"{e['sound']}\" at {e['at']:.2f} s" for e in plan["effects"]]
    text = "; ".join(parts) or "silent"
    return text + "".join(f" (left out: {d})" for d in plan["dropped"])


def sfx_clips(args: argparse.Namespace, data: dict, scenes: list[dict], out: Path, sfx=None, watcher=None) -> None:
    """Make the sound effects of the rendered clips, in two steps that each resume where they stopped.

    1. Watch. Software measures when things move in every rendered clip (sfx_motion), and a vision model is shown
       each movement up close (sfx_clip_client): it says what moves and what that would sound like, or that it has no
       sound (a presenter's gestures), and may add an ambience for the place. Each sound is placed at the START of its
       measured movement and is as long as the movement; the model never gives a time. Only what it is confident
       about is kept; a clip with nothing trusted stays silent. The decision is saved as
       sfx/<scene>_<half>.plan.json, so a clip is watched once.
    2. Make. Stable Audio Open (on this machine's GPU, app/clients/sfx_stable_audio_client.py) or ElevenLabs
       (app/clients/sfx_elevenlabs_client.py, --sfx-provider) makes each sound, and
       they are mixed into sfx/<scene>_<half>.wav exactly --clip-seconds long: the ambience under the whole clip, each
       one-off starting where its sound begins at the time of its movement. Assemble lays that file over its clip.

    Nothing is written in advance and nothing is guessed from the script: the effects come from the clip as rendered.
    H3's own audio is never used: the voice stage strips everything but speech from it."""
    sys.path.insert(0, str(ROOT))
    from app.utils.ffmpeg_utils import run_ffmpeg
    halves = [(scene, phase) for scene in scenes for phase, _, _ in scene_halves(scene)]
    unwatched = [(sc, ph) for sc, ph in halves if sfx_plan(out, sc["id"], ph) is None]
    for scene, phase in halves:
        plan = sfx_plan(out, scene["id"], phase)
        print(f"Sound effect plan: {scene['id']} {phase}: " + (sfx_summary(plan) if plan else "the rendered clip will be watched"))
    if not args.execute:
        print("Preview only. Add --execute to watch the clips and generate the sound effects.")
        return
    for scene, phase in unwatched:
        if not clip_path(out, scene["id"], phase).is_file():
            raise FileNotFoundError(f"Render the clip first, the sound effects are decided from it: {clip_path(out, scene['id'], phase)}")
    if unwatched:
        watcher = watcher or make_clip_client()
    for scene, phase in unwatched:
        plan = watch_clip(watcher, data, scene, phase, clip_path(out, scene["id"], phase), args.clip_seconds)
        saved = sfx_plan_path(out, scene["id"], phase)
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(plan, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"Watched {scene['id']} {phase}: {sfx_summary(plan)}", flush=True)
    todo = [(sc, ph, plan) for sc, ph in halves if (plan := sfx_plan(out, sc["id"], ph)) and sfx_has_sound(plan)
            and not _rendered(sfx_path(out, sc["id"], ph))]
    if not todo:
        print("Nothing to generate: every clip with a sound has its effects already, and the others stay silent.")
        return
    import tempfile
    sfx = sfx or make_sfx_client(args.sfx_provider, args.sfx_steps)
    with tempfile.TemporaryDirectory() as tmp:
        parts = []                                   # (scene, phase, "ambience" | "effect", text, at, length)
        for scene, phase, plan in todo:
            if plan["ambience"]:
                parts.append((scene, phase, "ambience", plan["ambience"], 0.0, args.clip_seconds))
            parts += [(scene, phase, "effect", e["sound"], e["at"], e.get("length", SFX_ONE_SHOT_SECONDS)) for e in plan["effects"]]
        raws = [Path(tmp) / f"part{n}.wav" for n in range(len(parts))]
        sfx.generate([(text, raw, args.seed + n, args.clip_seconds if kind == "ambience" else SFX_ONE_SHOT_SECONDS)
                      for n, ((_, _, kind, text, _, _), raw) in enumerate(zip(parts, raws))])
        for scene, phase, plan in todo:
            inputs, graph, count = [], [], 0              # `inputs` is ffmpeg's "-i path" pairs; `count` the tracks in them
            for n, ((sc, ph, kind, text, at, length_wanted), raw) in enumerate(zip(parts, raws)):
                if sc is not scene or ph != phase:
                    continue
                if kind == "ambience":
                    shape = (f"afade=t=in:d={SFX_FADE_OUT:g},afade=t=out:st={max(args.clip_seconds - SFX_FADE_OUT, 0):g}:"
                             f"d={SFX_FADE_OUT:g},volume={SFX_AMBIENCE_VOLUME:g},apad")
                else:
                    analysis = Path(tmp) / f"part{n}.s16.wav"
                    run_ffmpeg(["-i", raw, "-ac", "1", "-ar", "22050", "-c:a", "pcm_s16le", analysis], expect=analysis,
                               label="sfx onset")
                    onset = sound_start(analysis)
                    if onset is None:
                        print(f"Left out {scene['id']} {phase}: the sound model made silence for \"{text}\"")
                        continue
                    # the sound itself, from where it starts, as long as the movement it belongs to
                    length = min(length_wanted, SFX_ONE_SHOT_SECONDS - onset)
                    fade = min(SFX_FADE_OUT, length / 2)
                    ms = round(at * 1000)
                    shape = (f"atrim=start={onset:.3f}:duration={length:.3f},asetpts=PTS-STARTPTS,afade=t=in:d={SFX_FADE_IN:g},"
                             f"afade=t=out:st={max(length - fade, 0):.3f}:d={fade:.3f},adelay={ms}|{ms},apad")
                graph.append(f"[{count}:a]{shape}[c{count}]")
                inputs += ["-i", raw]
                count += 1
            if not count:
                continue
            target = sfx_path(out, scene["id"], phase)
            target.parent.mkdir(parents=True, exist_ok=True)
            mix = "".join(f"[c{i}]" for i in range(count))
            graph.append(f"{mix}amix=inputs={count}:normalize=0:duration=longest,"
                         f"afade=t=out:st={max(args.clip_seconds - SFX_FADE_OUT, 0):g}:d={SFX_FADE_OUT:g}[mixed]")
            run_ffmpeg([*inputs, "-filter_complex", ";".join(graph), "-map", "[mixed]", "-t", f"{args.clip_seconds:g}",
                        "-ar", "44100", target], expect=target, label="sfx mix")
            print(f"Saved {target}", flush=True)


# Size of the final video: every clip is scaled to it, whatever resolution it was rendered at.
OUTPUT_SIZES = {"720P": (1280, 720), "1080P": (1920, 1080)}
SUBTITLE_METHODS = ("boxed", "ass", "libass", "drawtext", "auto", "none")   # the renderer's burn methods, or no captions


def caption_cues(data: dict, out: Path, clip_seconds: float) -> list[tuple[int, int, str]]:
    """One caption per spoken half, on the assembled video's timeline: the half's line, shown from where its first
    word starts to where its last word ends in the audio that is laid over that half (the narrator's take or the
    character's converted voice). A half with no line or no audio gets no caption."""
    sys.path.insert(0, str(ROOT))
    from app.pipeline.renderer import fit_cue
    cues = []
    halves = [(sc, ph) for sc in data["scenes"] for ph, _, _ in scene_halves(sc)]
    for i, (scene, phase) in enumerate(halves):
        line, audio = spoken_line(scene, phase), audio_path(out, scene, phase)
        if not line or not _rendered(audio):
            continue
        first, last = speech_span(audio)
        slot_start, slot_end = round(i * clip_seconds * 1000), round((i + 1) * clip_seconds * 1000)
        start = slot_start + round(first * 1000)
        cues.append(fit_cue(start, slot_start + round(last * 1000) - start, slot_start, slot_end) + (line,))
    return cues


def burn_captions(args: argparse.Namespace, data: dict, out: Path, plain: Path, target: Path) -> None:
    """Burn the captions into the assembled video with the renderer the studio and the PDF review flow use
    (same wrapping, merging, styles and burn methods): plain -> target. The SRT stays in final/subs.srt."""
    sys.path.insert(0, str(ROOT))
    from app.pipeline.renderer import burn_subtitles, write_srt
    cues = caption_cues(data, out, args.clip_seconds)
    if not cues:
        print("No spoken lines with audio to caption; the video has no subtitles.")
        plain.replace(target)
        return
    srt = write_srt(cues, target.parent / "subs.srt")
    burned = burn_subtitles(target.parent, plain, srt, method=args.subtitles, language=data.get("language"))
    burned.replace(target)
    print(f"Burned {len(cues)} captions ({args.subtitles}); the video without them is {plain}")


def assemble_video(args: argparse.Namespace, data: dict, out: Path) -> None:
    if not 0 < args.clip_seconds <= args.seconds:
        raise ValueError("--clip-seconds must be positive and no longer than --seconds")
    if not 0 <= args.music_volume <= 1:
        raise ValueError("--music-volume must be between 0 and 1")
    if not 0 <= args.sfx_volume <= 1:
        raise ValueError("--sfx-volume must be between 0 and 1")
    if args.subtitles not in SUBTITLE_METHODS:
        raise ValueError(f"--subtitles must be one of {', '.join(SUBTITLE_METHODS)}")
    clips = [clip_path(out, scene["id"], phase)
             for scene in data["scenes"] for phase, _, _ in scene_halves(scene)]
    missing = [path for path in clips if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} clips; first: {missing[0]}")
    output = out / "final" / "video.mp4"
    if args.execute and output.exists():             # a preview only prints the command, so it may look at an existing video
        raise FileExistsError(f"Output exists; move it before reassembling: {output}")
    captioned = args.subtitles != "none"
    plain = output.with_name("video_no_subtitles.mp4") if captioned else output   # ffmpeg writes this; captions go on top
    inputs = [item for path in clips for item in ("-i", str(path))]
    total_seconds = args.clip_seconds * len(clips)
    # Converted character voices (voice stage) and the narrator's takes (narrate stage), one per half,
    # placed at their clip's start.
    placed = [(i, audio_path(out, scene, phase))
              for i, (scene, phase) in enumerate((sc, ph) for sc in data["scenes"] for ph, _, _ in scene_halves(sc))
              if _rendered(audio_path(out, scene, phase))]
    # The sound effects, one per half, placed at their clip's start like the voices.
    placed_sfx = [(i, sfx_path(out, scene["id"], phase))
                  for i, (scene, phase) in enumerate((sc, ph) for sc in data["scenes"] for ph, _, _ in scene_halves(sc))
                  if _rendered(sfx_path(out, scene["id"], phase))]
    width, height = OUTPUT_SIZES[args.output_resolution]
    filters = [f"[{i}:v]trim=duration={args.clip_seconds},setpts=PTS-STARTPTS,"
               f"fps=24,scale={width}:{height}:flags=lanczos,setsar=1,format=yuv420p[v{i}]"
               for i in range(len(clips))]
    filters.append("".join(f"[v{i}]" for i in range(len(clips))) +
                   f"concat=n={len(clips)}:v=1:a=0[vout]")
    command = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *inputs]
    voice = args.voice
    music = args.music
    if voice and not voice.is_file():
        raise FileNotFoundError(voice)
    if music and not music.is_file():
        raise FileNotFoundError(music)
    if music and not voice and not placed and not placed_sfx:
        raise ValueError("Music requires --voice, narration, voiced speaking scenes or sound effects so the final audio has a defined length")
    next_input = len(clips)
    speech = []                                   # labels of the speech tracks to mix
    if voice:
        command += ["-i", str(voice)]
        filters.append(f"[{next_input}:a]aresample=48000,volume=1[voice]")
        speech.append("[voice]")
        next_input += 1
    chars = []
    for i, path in placed:
        command += ["-i", str(path)]
        ms = round(i * args.clip_seconds * 1000)
        fade = max(args.clip_seconds - 0.06, 0)
        filters.append(f"[{next_input}:a]atrim=duration={args.clip_seconds:g},afade=t=out:st={fade:g}:d=0.06,"
                       f"aresample=48000,adelay={ms}|{ms}[cv{i}]")
        chars.append(f"[cv{i}]")
        next_input += 1
    if chars:
        if len(chars) > 1:
            filters.append("".join(chars) + f"amix=inputs={len(chars)}:normalize=0:duration=longest[chars]")
            speech.append("[chars]")
        else:
            speech.append(chars[0])
    effects = []
    for i, path in placed_sfx:
        command += ["-i", str(path)]
        ms = round(i * args.clip_seconds * 1000)
        filters.append(f"[{next_input}:a]atrim=duration={args.clip_seconds:g},aresample=48000,"
                       f"aformat=channel_layouts=stereo,adelay={ms}|{ms}[sx{i}]")
        effects.append(f"[sx{i}]")
        next_input += 1
    has_audio = bool(speech) or bool(effects)
    if has_audio:
        if len(speech) > 1:
            filters.append("".join(speech) + "amix=inputs=2:normalize=0:duration=longest[speech]")
            speech = ["[speech]"]
        if effects:
            # each effect lives inside its own clip slot, so they never overlap: summing them is exact
            filters.append("".join(effects) + f"amix=inputs={len(effects)}:normalize=0:duration=longest,"
                           f"volume={args.sfx_volume}[sfx]" if len(effects) > 1
                           else f"{effects[0]}volume={args.sfx_volume}[sfx]")
            if speech:                   # the effects duck while anyone speaks, then come back up
                # the compressor ends with its key, so the key is padded with silence: effects after the last
                # spoken clip must still play
                filters.append(f"{speech[0]}aformat=channel_layouts=stereo,asplit=2[speech_key][speech_mix]")
                filters.append("[speech_key]apad[speech_key_held]")
                filters.append(f"[sfx][speech_key_held]sidechaincompress={SFX_DUCK}[sfx_ducked]")
                filters.append("[speech_mix][sfx_ducked]amix=inputs=2:normalize=0:duration=longest[with_sfx]")
                speech = ["[with_sfx]"]
            else:
                speech = ["[sfx]"]
        if music:
            command += ["-stream_loop", "-1", "-t", str(total_seconds), "-i", str(music)]
            filters.append(f"[{next_input}:a]aresample=48000,volume={args.music_volume}[music]")
            filters.append(f"{speech[0]}[music]amix=inputs=2:duration=first:normalize=0,apad[aout]")
        else:
            filters.append(f"{speech[0]}apad[aout]")
    command += ["-filter_complex", ";".join(filters), "-map", "[vout]"]
    if has_audio:
        command += ["-map", "[aout]", "-c:a", "aac", "-b:a", "192k"]
    else:
        command += ["-an"]
    command += ["-c:v", "libx264", "-crf", "19", "-preset", "medium",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-t", str(total_seconds), str(plain)]
    print(shlex.join(command))
    if not args.execute:
        print("Preview only. Add --execute to assemble the video." +
              (f" Subtitles ({args.subtitles}) are burned in afterwards." if captioned else ""))
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(command, check=True)
    if captioned:
        burn_captions(args, data, out, plain, output)
    print(output)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validate", "sheet", "frames", "review", "render", "voice", "narrate", "sfx", "assemble"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--scene", action="append", default=[], help="Process only this scene ID; repeatable")
    parser.add_argument("--execute", action="store_true", help="Perform paid image/GPU work or write final video")
    parser.add_argument("--image-model", default="gpt-image-2")
    parser.add_argument("--image-size", default="1536x864")
    parser.add_argument("--image-quality", choices=("low", "medium", "high"), default="medium")
    parser.add_argument("--phase", choices=PHASES,
                        help="frames: generate only this frame of the selected scenes (the others are left as they are)")
    parser.add_argument("--prompt", help="frames: use this text instead of the written prompt for the frame --phase names "
                                         "(one --scene): the GPT prompt, or the finished prompt for a MiniMax frame (used as it is, not written again)")
    parser.add_argument("--edit-from", type=Path,
                        help="frames: edit this picture (the current start frame) instead of drawing a new one; "
                             "--prompt is then the change to make")
    parser.add_argument("--style-reference", type=Path)
    parser.add_argument("--frame-engine", choices=FRAME_ENGINES, default="gpt",
                        help="gpt: every frame on the OpenAI image API; gpt_minimax: start frames on OpenAI, "
                             "middle and end frames (edits) on MiniMax H3-Image in ComfyUI (H3_COMFY_URL)")
    parser.add_argument("--minimax-megapixels", type=float, default=4, choices=(1, 4, 8, 16, 24),
                        help="Size of a MiniMax frame, in megapixels, at the shape of the frame it edits")
    parser.add_argument("--minimax-steps", type=int, help="MiniMax sampling steps (default: the official 6)")
    parser.add_argument("--minimax-cfg", type=float, help="MiniMax CFG scale (default: the official 1.0)")
    parser.add_argument("--minimax-seed", type=int, default=900, help="Seed of every MiniMax frame")
    parser.add_argument("--minimax-enhance", action=argparse.BooleanOptionalAction, default=True,
                        help="Let MiniMax's prompt writer look at the frame and write the edit prompt")
    parser.add_argument("--workers", type=int, default=4,
                        help="Scenes whose frames are generated at the same time (each scene stays sequential)")
    parser.add_argument("--runner", type=Path, default=DEFAULT_RUNNER)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--lora", type=Path, default=DEFAULT_LORA)
    parser.add_argument("--backend", default="diffusion=cuda0,te=cuda1,vae=cuda0")
    parser.add_argument("--max-vram", default="cuda0=43,cuda1=39")
    parser.add_argument("--seconds", type=float, default=None,
                        help="MiniMax duration per clip (default: the manifest's clip_seconds, else 5)")
    parser.add_argument("--steps", type=int, default=None,
                        help="Sampling steps (default: 12 for the server, 4 for the local sd-cli with the turbo LoRA)")
    parser.add_argument("--resolution", help="Short side for server renders, e.g. 480P or 768P (default: 768P)")
    parser.add_argument("--server-url", help="MiniMax FL2VA sd-server base URL (default: MINIMAX_H3_FL2VA_URL)")
    parser.add_argument("--seed", type=int, default=900)
    parser.add_argument("--clip-seconds", type=float, default=None,
                        help="Trim each rendered clip to this duration (default: the manifest's clip_seconds, else 5)")
    parser.add_argument("--voice", type=Path, help="Optional full-video narration audio")
    parser.add_argument("--music", type=Path, help="Optional looping music audio")
    parser.add_argument("--music-volume", type=float, default=0.10)
    parser.add_argument("--sfx-volume", type=float, default=DEFAULT_SFX_VOLUME,
                        help="Level of the sound effects under the speech (0 to 1)")
    parser.add_argument("--subtitles", choices=SUBTITLE_METHODS, default="boxed",
                        help="Burn each spoken line in as a subtitle with this renderer method (boxed is the studio's "
                             "rounded box); none leaves the video without")
    parser.add_argument("--output-resolution", choices=tuple(OUTPUT_SIZES), default="720P",
                        help="Size of the final video: 720P is 1280x720, 1080P is 1920x1080")
    parser.add_argument("--sfx-provider", choices=SFX_PROVIDERS, default="stable_audio",
                        help="Who makes the sound effects: Stable Audio Open on this machine's GPU (free) or ElevenLabs (paid)")
    parser.add_argument("--sfx-steps", type=int, default=DEFAULT_SFX_STEPS,
                        help="Stable Audio Open sampling steps for the sound effects")
    args = parser.parse_args(argv)
    try:
        data = load_manifest(args.manifest)
        args.seconds = clip_seconds(data) if args.seconds is None else args.seconds
        args.clip_seconds = clip_seconds(data) if args.clip_seconds is None else args.clip_seconds
        scenes = selected_scenes(data, args.scene)
        out = output_dir(args)
        if args.stage == "validate":
            print(f"Valid manifest: {len(data['scenes'])} scenes; selected {len(scenes)}; output {out}")
        elif args.stage == "sheet":
            generate_sheet(args, data, out)
        elif args.stage == "frames":
            minimax = make_minimax_frames(args.minimax_megapixels, args.minimax_seed, args.minimax_enhance, args.minimax_steps, args.minimax_cfg) if args.frame_engine == "gpt_minimax" and args.execute else None
            generate_frames(args, data, scenes, out, minimax=minimax)
        elif args.stage == "review":
            review_frames(data, out)
        elif args.stage == "render":
            render_video(args, data, scenes, out)
        elif args.stage == "voice":
            voice_clips(args, data, scenes, out)
        elif args.stage == "narrate":
            narrate_clips(args, data, scenes, out)
        elif args.stage == "sfx":
            sfx_clips(args, data, scenes, out)
        else:
            assemble_video(args, data, out)
        return 0
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
