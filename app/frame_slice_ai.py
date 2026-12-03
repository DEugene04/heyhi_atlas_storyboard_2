"""
app/frame_slice_ai.py — the "write the storyboard for me" half of the frame slice UI.

The user describes the video in a few sentences; a GPT model writes what a person
would otherwise type by hand into step 1. Four stages, each one button in the UI,
each stateless (the browser sends the draft it has, gets the new pieces back, and
merges them into its draft; nothing is saved until the user saves the project):

    POST /frame-slice/ai/script     brief            -> shots (id, title, beat)
    POST /frame-slice/ai/style      brief + script   -> style text + style sheet
    POST /frame-slice/ai/frames     + style + sheet  -> start / middle / end / motion per shot
    POST /frame-slice/ai/narration  + frame prompts  -> two spoken sentences per shot

Quality comes from three things: the rules below (what makes a shot work for this
pipeline), the shipped Vox phishing storyboard used as the worked example in every
prompt, and checks on the model's answer (shape, ids, sentence length) with one
retry that tells the model what was wrong. Output is also schema-constrained.

503 = no OpenAI key on this machine, 502 = the model call failed or kept returning
unusable output, 422 = bad input (for example frames requested before a script).
"""
from __future__ import annotations

import json
import os
import re
from typing import Callable

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.paths import REPO_ROOT
from bench import h3_three_frame_pipeline as h3

router = APIRouter(prefix="/frame-slice/ai", tags=["Frame slice AI"])

MODEL = os.environ.get("ATLAS_FRAME_SLICE_LLM", "gpt-5.5")
REASONING = os.environ.get("ATLAS_FRAME_SLICE_REASONING", "medium")
EXAMPLE = REPO_ROOT / "bench" / "examples" / "h3_vox_phishing_example.json"

# One shot is two 5 s halves; a spoken sentence must fit inside its half.
WORDS_MIN, WORDS_MAX = 7, 11
WORDS_ASK = "8 to 10"
DEFAULT_STYLE_DIRECTION = (
    "Vox-style flat editorial mixed-media collage animation: warm cream paper base, thick "
    "ink-black outlines, flat fills, cutout paper characters, halftone dot shadows, doodle accents")


# ------------------------------------------------------------------ models
class Brief(BaseModel):
    brief: str = Field(min_length=10, max_length=4000)   # what the video is about and should explain
    audience: str = Field(default="", max_length=300)
    language: str = Field(default="English", max_length=40)


class Shot(BaseModel):
    id: str
    title: str = ""
    beat: str = ""
    motion_a: str = ""
    motion_b: str = ""


class ScriptIn(Brief):
    scenes: int = Field(default=5, ge=1, le=8)             # chapters of the video
    shots_per_scene: int = Field(default=3, ge=1, le=5)    # 10 s shots per chapter


class StyleIn(Brief):
    visual_style: str = Field(default="", max_length=600)  # optional look; Vox collage when empty
    shots: list[Shot] = []                                 # the script, when there is one


class FramesIn(Brief):
    style: str = Field(min_length=1)
    sheet: dict
    shots: list[Shot] = Field(min_length=1)


class NarrationIn(Brief):
    shots: list[Shot] = Field(min_length=1)


# ------------------------------------------------------------------ the model call
def _client():
    from dotenv import load_dotenv
    load_dotenv(REPO_ROOT / ".env")                        # never overrides the real environment
    key = os.getenv("HEYHI_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not key:
        raise HTTPException(503, "no OpenAI API key on this machine (HEYHI_OPENAI_API_KEY)")
    from openai import OpenAI
    return OpenAI(api_key=key, timeout=600)


def _generate(system: str, user: str, name: str, schema: dict, check: Callable[[dict], dict],
              attempts: int = 2) -> dict:
    """Ask for schema-constrained JSON, run `check` (raises ValueError listing every problem),
    and on failure ask once more with the problems spelled out."""
    import openai
    client = _client()
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    extra = {"reasoning_effort": REASONING} if REASONING else {}
    problems = ""
    for _ in range(attempts):
        try:
            resp = client.chat.completions.create(
                model=MODEL, messages=messages, **extra,
                response_format={"type": "json_schema",
                                 "json_schema": {"name": name, "strict": True, "schema": schema}})
        except openai.OpenAIError as exc:
            raise HTTPException(502, f"OpenAI request failed: {exc}")
        raw = resp.choices[0].message.content or ""
        try:
            return check(json.loads(raw))
        except ValueError as exc:
            problems = str(exc)
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user", "content": "Your answer has these problems:\n" + problems +
                          "\nFix every one and return the complete JSON again."}]
    raise HTTPException(502, f"the model kept returning unusable output:\n{problems}")


def _obj(**props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


_STR = {"type": "string"}


def _arr(item: dict) -> dict:
    return {"type": "array", "items": item}


def _brief_block(b: Brief) -> str:
    lines = [f"Video brief: {b.brief.strip()}", f"Language of the narration: {b.language.strip() or 'English'}"]
    if b.audience.strip():
        lines.append(f"Audience: {b.audience.strip()}")
    return "\n".join(lines)


def _example() -> dict:
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def _words(text: str) -> int:
    return len(text.split())


def _shot_id(chapter: int, shot: int) -> str:
    return f"scene{chapter}_shot{shot}"


# --- the style sheet's assets: the only things a frame may contain.
# The image model sees the sheet as a picture with no labels, so the ONLY way a frame prompt can point at an
# asset is by repeating the sheet's own words. A character is known by its name (the text before the first
# ":" or ","); a prop is known by its whole (short) description.
PROP_WORDS_MAX = 14
MAX_ASSETS_PER_SHOT = 4


def _norm(text: str) -> str:
    t = re.sub(r"\s+", " ", text.lower()).strip(" .")
    return re.sub(r"^(a|an|the) ", "", t)


def _asset_phrases(sheet: dict) -> dict[str, str]:
    """asset key (what the model lists in `uses`) -> the normalised phrase its start frame must contain."""
    out = {}
    for c in sheet.get("characters", []):
        name = re.split(r"[:,]", c, maxsplit=1)[0].strip()
        out[name] = _norm(name)
    for p in sheet.get("props", []):
        out[p] = _norm(p)
    return out


def _require_ids(got: list[dict], want: list[str], what: str) -> list[str]:
    ids = [g.get("id") for g in got]
    problems = []
    if ids != want:
        problems.append(f"{what}: return exactly these ids in this order: {want}; you returned {ids}")
    return problems


# ------------------------------------------------------------------ 1. script
SCRIPT_SYSTEM = """You are the story editor for short animated explainer videos made from illustrated shots.
Every shot is 10 seconds: a still illustration that animates through one action, with one teaching
sentence narrated per 5 seconds. Your job is the shot list: what each shot teaches and what the viewer sees.

Rules:
- The video TEACHES. Every shot carries one clear idea, fact or step that serves the brief; the picture is
  a visual metaphor or demonstration of that idea, never decoration. The narrator explains meaning, the
  picture shows it.
- Shot 1 opens with a hook that makes the viewer care; the last shot closes with a concrete takeaway the
  viewer can act on. In between, ideas build in a logical order and each shot hands over to the next.
- A chapter (scene) is one topic of the video; its shots go deeper step by step. Chapter order is the arc
  of the whole video.
- A beat is 2 or 3 sentences: first the idea being taught, then what the illustration shows to carry it
  (objects, characters, the visible action). Keep visuals simple: at most three things on screen, one clear
  action, readable at thumbnail size.
- Plan the visuals around a few simple, rigid objects that always keep the same shape. Show change by moving,
  growing, shrinking, tilting, glowing or changing colour - never by turning one object into a different one
  (a sprout that becomes a tree, a coin that becomes a plant). Metaphors that need an object to transform cannot
  be drawn consistently.
- Use a small recurring cast (at most three characters) and a consistent visual language: once an object
  stands for something (a clock for pressure, a shield for safety), it keeps that meaning in every shot.
- Illustrations contain no readable text, letters, numbers or logos: ideas are carried by icons, shapes,
  characters and motion. Never plan a shot that depends on writing.
- Be accurate. Do not invent statistics or claims the brief does not support.
- Shot titles are 2 to 5 words, like a slide heading."""


def _script_schema() -> dict:
    return _obj(chapters=_arr(_obj(name=_STR, shots=_arr(_obj(title=_STR, beat=_STR)))))


@router.post("/script")
def write_script(body: ScriptIn) -> dict:
    ex = _example()["scenes"]
    sample = [{"title": s["title"], "beat": s["motion_a"] + " " + s["motion_b"]} for s in ex[:3]]
    user = (f"{_brief_block(body)}\n\nWrite {body.scenes} chapters of exactly {body.shots_per_scene} shots each "
            f"({body.scenes * body.shots_per_scene} shots, {body.scenes * body.shots_per_scene * 10} seconds in total).\n"
            "For orientation only, this is the kind of titles and visual action a finished shot list ends up with "
            f"(a different topic, phishing emails; never reuse its content):\n{json.dumps(sample, indent=1)}")

    def check(data: dict) -> dict:
        chapters, problems = data.get("chapters", []), []
        if len(chapters) != body.scenes:
            problems.append(f"need exactly {body.scenes} chapters, got {len(chapters)}")
        for ci, ch in enumerate(chapters, 1):
            if len(ch["shots"]) != body.shots_per_scene:
                problems.append(f"chapter {ci} needs exactly {body.shots_per_scene} shots, got {len(ch['shots'])}")
            for si, s in enumerate(ch["shots"], 1):
                if not s["title"].strip() or not s["beat"].strip():
                    problems.append(f"chapter {ci} shot {si} has an empty title or beat")
        if problems:
            raise ValueError("\n".join(problems))
        return {"scenes": [
            {"id": _shot_id(ci, si), "title": f"S{ci}: {s['title'].strip()}", "beat": s["beat"].strip()}
            for ci, ch in enumerate(chapters, 1) for si, s in enumerate(ch["shots"], 1)]}

    return _generate(SCRIPT_SYSTEM, user, "shot_list", _script_schema(), check)


# ------------------------------------------------------------------ 2. style + style sheet
STYLE_SYSTEM = """You are the art director for a short animated explainer. You define the look once, so that
every image generated later (by an image model) belongs to the same world.

You return:
1. style: one paragraph appended to EVERY image prompt. Name the medium and technique, the line quality, the fill
   style, the palette in plain colour words, the texture, how characters are drawn, and end with the rules:
   no photorealism, no readable text, letters, numbers or logos anywhere (use icons and shapes), and "keep the
   same character and prop designs in every frame".
2. sheet: the content of one reference page that every start frame is generated from.
   - palette: the named hex colours of the look (5 to 7), plus background tints, texture and edge treatment.
   - characters: the recurring cast, at most three, each written "Name: description" (a one-word name, a colon),
     then age/role, hair, clothing with colours, skin tone, face style and one distinctive trait. Detailed enough
     that an illustrator draws the same person every time. A creature or mascot counts as a character. Include
     only characters the story needs.
   - props: 6 to 10 objects or icons the video's shots actually use. Each prop is ONE rigid object with one fixed
     shape: "an envelope icon with a red exclamation badge", "a teal shield with a white check mark". Write each as
     a short noun phrase of at most 12 words (article, object, its colour, its one identifying detail), no
     explanations and no "used for". A prop never changes into another object, has no moving parts and carries no
     text. Make the silhouettes clearly different from each other, so none can be mistaken for another. Frame
     prompts will repeat these exact words, so choose words a person would naturally repeat.
   - backgrounds: 4 to 6 flat settings or tints (with texture), distinct enough to separate chapters. Describe each
     purely visually (colour, texture, simple shapes), like "solid yellow with a soft paper texture". Never name a
     background after a chapter or purpose ("chapter start", "payday field"): the image model would take it literally.
Everything must fit the topic and the audience. Do not copy the worked example's cast or props; match its level of detail."""


def _style_schema() -> dict:
    return _obj(style=_STR, sheet=_obj(palette=_STR, characters=_arr(_STR), props=_arr(_STR), backgrounds=_arr(_STR)))


@router.post("/style")
def write_style(body: StyleIn) -> dict:
    ex = _example()
    shots = [{"title": s.title, "beat": s.beat} for s in body.shots]
    direction = body.visual_style.strip() or DEFAULT_STYLE_DIRECTION
    user = (f"{_brief_block(body)}\n\nVisual direction: {direction}\n\n"
            + (f"Shot list the visuals must serve (props and characters should cover what these beats show):\n"
               f"{json.dumps(shots, indent=1)}\n\n" if shots else "")
            + "Worked example of the required level of detail (a different video, about phishing emails):\n"
            + json.dumps({"style": ex["style"], "sheet": ex["sheet"]}, indent=1, ensure_ascii=False))

    def check(data: dict) -> dict:
        sheet = data["sheet"]
        try:
            h3.validate_sheet(sheet)
        except ValueError as exc:
            raise ValueError(str(exc))
        problems = []
        if not data["style"].strip():
            problems.append("style is empty")
        if len(sheet["characters"]) > 3:
            problems.append("at most 3 characters")
        for c in sheet["characters"]:
            if not re.match(r"^[^:,]{1,30}[:,]", c):
                problems.append(f"character must start with its name followed by ':': {c[:60]!r}")
        for p in sheet["props"]:
            if _words(p) > PROP_WORDS_MAX:
                problems.append(f"prop is too long ({_words(p)} words, at most 12): {p[:80]!r}")
        if len(sheet["props"]) > 10:
            problems.append("at most 10 props")
        if not sheet["characters"] or not sheet["props"] or not sheet["backgrounds"] or not sheet["palette"].strip():
            problems.append("palette, characters, props and backgrounds must all be filled in")
        if problems:
            raise ValueError("\n".join(problems))
        return {"style": data["style"].strip(), "sheet": sheet}

    return _generate(STYLE_SYSTEM, user, "style_sheet", _style_schema(), check)


# ------------------------------------------------------------------ 3. frame prompts
FRAMES_SYSTEM = """You write the image and motion prompts for illustrated animation shots. For each shot there are
three frames generated in order by an image model, then two video clips (start to middle, middle to end), each
5 seconds, generated from those frames:
  start  - the opening frame, generated from the style sheet image;
  middle - an EDIT of the start frame;
  end    - an EDIT of the middle frame.
The video model then animates between consecutive frames, so the frames must differ visibly and the motion text
must describe exactly that difference.

Rules:
- ASSETS. The style sheet is an image with no labels; the image model finds an asset on it only by the words you
  use. So `uses` lists the sheet assets this shot contains (at most 4), and the start frame writes each one with
  EXACTLY the sheet's words: a character by its name, a prop by its full description verbatim ("an envelope icon with
  a red exclamation badge", never "a mail icon" or "the letter"). Draw nothing that is not in `uses`: no other
  character, creature, object or icon, not even small decorations (the style's flat doodle accents are fine).
- The image model sees the style sheet ONLY when it draws the start frame; middle and end are edits of the
  previous frame image. So every asset the shot needs must already be in start - an object that "appears later"
  starts small, dim or at the edge of the frame and grows, moves or brightens into view. Never introduce a new
  asset in middle or end.
- Pick the background so it contrasts with every asset in the shot. An asset keeps its sheet colours, so never put
  a yellow asset on the yellow background, a teal asset on the teal one, and so on: it would dissolve into it.
- An asset keeps one rigid design in every frame. Change it only by moving, resizing, tilting, glowing, tinting or
  posing it - never redraw it as a different object, never split or merge assets.
- start describes the whole composition once: the background (one of the sheet's backgrounds, described by its
  colour and texture only, never by a label), then each asset in `uses` with the exact sheet words, where it sits in
  the frame and its pose. Wide shot, simple: at most three main things on screen.
- middle and end begin with "Same background" / "Same scene" and say only what changed: positions, poses, sizes,
  tints, expressions. Refer to each asset by the same words you used in start (a short form is fine); they contain
  only assets from `uses`. The change between frames must be big enough to see at thumbnail size,
  and it must carry the shot's teaching beat - the viewer should understand the idea from the frames alone.
- Keep one action per half.
- motion_a is one sentence (under 28 words) of visible movement from start to middle; motion_b from middle to end.
  Use concrete verbs for what moves. Describe motion, not mood.
- Never ask for text, letters, numbers, labels, captions, logos or writing on screen: show ideas with icons, shapes,
  colour and expressions. Never mention camera cuts.
- Leave the bottom of the frame quiet (subtitles go there).
Return one entry per shot, in the order and with the ids given."""


FRAMES_EXAMPLE = [
    {"id": "scene1_shot1", "title": "S1: A message arrives",
     "uses": ["Mia", "Phisher", "an open laptop with a plain cream screen", "an envelope icon with a red exclamation badge"],
     "start": "Solid Vox yellow background with a soft paper texture. Wide shot. Mia sits at a plain desk on the left with an "
              "open laptop with a plain cream screen, relaxed. A small envelope icon with a red exclamation badge sits low "
              "in the top-right corner of the frame. Phisher peeks over the top edge of the laptop on the right, holding a "
              "tiny fishing rod, the line not yet dropped.",
     "middle": "Same background, desk and laptop. The envelope icon has floated to the center above the laptop and grown, "
               "Mia leans toward it with raised eyebrows, Phisher's fishing line now dangles toward the screen.",
     "end": "Same scene. The envelope icon is large and glowing above the laptop, Mia stares at it with wide eyes, "
            "Phisher grins with the hook hanging right above the envelope.",
     "motion_a": "The small envelope icon floats to the center and grows while Mia leans toward it and the fish lowers its line.",
     "motion_b": "The envelope grows and glows as Mia stares and the fish grins above it."},
    {"id": "scene2_shot1", "title": "S2: Check the sender",
     "uses": ["Mia", "a magnifying glass with a thick ink rim", "an envelope icon with a red exclamation badge"],
     "start": "Cream paper background with faint halftone dots. A large envelope icon with a red exclamation badge in the "
              "center, a small blank sender badge on its corner. Mia stands on the left holding up a magnifying glass with "
              "a thick ink rim, still away from the envelope.",
     "middle": "Same background. The magnifying glass is held over the sender badge, the badge is enlarged inside the lens, "
               "Mia's eyebrows are raised.",
     "end": "Same scene. The magnifying glass fills the center, a red X doodle appears beside the envelope, Mia looks shocked.",
     "motion_a": "Mia sweeps the magnifying glass over the envelope's sender badge, which grows inside the lens.",
     "motion_b": "A red X pops up next to the envelope as Mia's eyes widen."},
    {"id": "scene4_shot1", "title": "S4: Hit report",
     "uses": ["a teal shield with a white check mark", "an envelope icon with a red exclamation badge", "a trash bin with a teal shield on it"],
     "start": "Soft sky blue paper with torn cream strips along the bottom. A teal shield with a white check mark sits on the "
              "right, a plain cursor arrow beside it. An envelope icon with a red exclamation badge floats on the left. A "
              "trash bin with a teal shield on it stands at the bottom right.",
     "middle": "Same background. The cursor arrow touches the teal shield, which glows, and the envelope icon lifts upward.",
     "end": "Same scene. The envelope icon has dropped into the trash bin and a teal check mark pops up above it.",
     "motion_a": "The cursor moves to the teal shield, which glows, and the envelope lifts up.",
     "motion_b": "The envelope flies into the bin and a teal check mark pops up."},
]


def _frames_schema(keys: list[str]) -> dict:
    """`uses` is an enum of the sheet's assets: the model cannot list one that does not exist."""
    return _obj(shots=_arr(_obj(id=_STR, uses=_arr({"type": "string", "enum": keys}), start=_STR, middle=_STR,
                                end=_STR, motion_a=_STR, motion_b=_STR)))


@router.post("/frames")
def write_frames(body: FramesIn) -> dict:
    try:
        h3.validate_sheet(body.sheet)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    if any(not s.beat.strip() for s in body.shots):
        raise HTTPException(422, "every shot needs its script (beat) first: generate the script, or write it")
    phrases = _asset_phrases(body.sheet)
    if not phrases:
        raise HTTPException(422, "the style sheet has no characters or props to draw from")
    ids = [s.id for s in body.shots]
    user = (f"{_brief_block(body)}\n\nStyle (appended to every image later; do not repeat it in the frames):\n{body.style}\n\n"
            f"Style sheet (the only characters, props and backgrounds available):\n{json.dumps(body.sheet, indent=1, ensure_ascii=False)}\n\n"
            "Assets: list in `uses` and write in start with exactly these words (a character by name):\n"
            + "\n".join(f"- {k}" for k in phrases) + "\n\n"
            f"Shots to write, in order:\n{json.dumps([{'id': s.id, 'title': s.title, 'beat': s.beat} for s in body.shots], indent=1, ensure_ascii=False)}\n\n"
            "Worked example of the expected prompts, written for a different video's sheet (phishing emails). Note how "
            "every asset in `uses` appears in start with the sheet's exact words, and how middle and end only move or "
            "transform what start already contains:\n" + json.dumps(FRAMES_EXAMPLE, indent=1, ensure_ascii=False))

    def check(data: dict) -> dict:
        got = data["shots"]
        problems = _require_ids(got, ids, "shots")
        for g in got:
            if not problems:
                start = _norm(g["start"])
                if not g["uses"] or len(g["uses"]) > MAX_ASSETS_PER_SHOT:
                    problems.append(f"{g['id']}: `uses` needs 1 to {MAX_ASSETS_PER_SHOT} assets, got {len(g['uses'])}")
                for key in g["uses"]:
                    if phrases[key] not in start:
                        problems.append(f"{g['id']}: start must contain \"{phrases[key]}\" exactly as the sheet words it "
                                        f"(every asset in `uses` has to be in the start frame)")
                scene = {k: g[k] for k in ("id", "start", "middle", "end", "motion_a", "motion_b")}
                try:
                    h3.validate_scene(scene)
                except ValueError as exc:
                    problems.append(str(exc))
                for k in ("middle", "end"):
                    if not g[k].lower().startswith("same"):
                        problems.append(f"{g['id']}: '{k}' must begin with 'Same ...' and describe only the change")
        if problems:
            raise ValueError("\n".join(problems))
        return {"scenes": [{k: v for k, v in g.items() if k != "uses"} for g in got]}

    return _generate(FRAMES_SYSTEM, user, "frame_prompts", _frames_schema(list(phrases)), check, attempts=3)


# ------------------------------------------------------------------ 4. narration
NARRATION_SYSTEM = """You write the voice-over for a short animated explainer. One narrator, one voice, from the first
word to the last. Each shot is 10 seconds: sentence one is spoken over the first 5 seconds, sentence two over the
next 5 seconds, while the picture shows the matching motion.

Rules:
- The narrator is a teacher, not a describer. Each sentence states an idea, fact or instruction that the picture
  illustrates and explains why it matters. Never narrate the characters' physical actions ("she bites her lip");
  explain what the image means.
- Sentence one must fit what is on screen in the first half (motion_a) and sentence two the second half (motion_b):
  the viewer should hear about the thing at the moment they see it.
- Exactly TWO sentences per shot, each """ + WORDS_ASK + """ words (about 4 seconds spoken; never more than 11).
  Count them. Short, spoken, conversational; second person where natural ("you").
- Every sentence must be a complete, true, meaningful thought that makes sense on its own, without seeing the
  picture. Read each one as a listener would: if it is vague, awkward or says nothing, rewrite it with a real point.
  Do not pad with filler to hit the word count.
- The video is one continuous piece: connect shots with natural transitions (first, next, then, so, and remember),
  vary the openings, do not repeat a phrase. Shot 1 opens with a hook; the last shot ends with a clear takeaway.
- No character names, no stage directions, no quotation marks, no digits, no lists, no emoji. Write numbers as words.
- Be accurate and stay inside the brief. Write in the requested language."""

NARRATION_EXAMPLE = {
    "scene1_shot1": ["Phishing starts with a tempting message that looks important.",
                     "But a hidden hook is already waiting behind that envelope."],
    "scene2_shot2": ["Next, hover over links to preview where they really go.",
                     "If the destination looks wrong, never trust the clickable text."],
    "scene4_shot3": ["One report protects more than your own inbox.",
                     "It strengthens the whole workplace against future attacks."],
}


def _narration_schema() -> dict:
    return _obj(shots=_arr(_obj(id=_STR, first=_STR, second=_STR)))


@router.post("/narration")
def write_narration(body: NarrationIn) -> dict:
    if any(not (s.motion_a.strip() and s.motion_b.strip()) for s in body.shots):
        raise HTTPException(422, "every shot needs its motion text first: generate the frame prompts, or write them")
    ex = {s["id"]: s for s in _example()["scenes"]}
    sample = [{"id": i, "first_half_shows": ex[i]["motion_a"], "second_half_shows": ex[i]["motion_b"],
               "first": n[0], "second": n[1]} for i, n in NARRATION_EXAMPLE.items()]
    ids = [s.id for s in body.shots]
    shots = [{"id": s.id, "title": s.title, "idea_to_teach": s.beat,
              "first_half_shows": s.motion_a, "second_half_shows": s.motion_b} for s in body.shots]
    user = (f"{_brief_block(body)}\n\nShots, in order:\n{json.dumps(shots, indent=1, ensure_ascii=False)}\n\n"
            "Worked example of the voice and length (a different video, about phishing emails; never reuse its sentences):\n"
            + json.dumps(sample, indent=1, ensure_ascii=False))

    def check(data: dict) -> dict:
        got = data["shots"]
        problems = _require_ids(got, ids, "shots")
        if not problems:
            for g in got:
                for k in ("first", "second"):
                    n = _words(g[k])
                    if not WORDS_MIN <= n <= WORDS_MAX:
                        problems.append(f"{g['id']} {k} has {n} words, needs {WORDS_ASK}: \"{g[k]}\"")
        if problems:
            raise ValueError("\n".join(problems))
        return {"scenes": [{"id": g["id"], "narration_a": g["first"].strip(), "narration_b": g["second"].strip()}
                           for g in got]}

    return _generate(NARRATION_SYSTEM, user, "narration", _narration_schema(), check)
