"""
app/frame_slice_ai.py — the "write the storyboard for me" half of the frame slice UI.

The user describes the video in a few sentences; a GPT model writes what a person
would otherwise type by hand into step 1. Five stages, each one button in the UI,
each stateless (the browser sends the draft it has, gets the new pieces back, and
merges them into its draft; nothing is saved until the user saves the project):

    POST /frame-slice/ai/script   brief           -> cast + shots (id, title, beat, kind, voice)
    POST /frame-slice/ai/style    brief + script  -> style text + style sheet
    POST /frame-slice/ai/frames   + style + sheet -> start / middle / end / motion per shot
    POST /frame-slice/ai/lines    + frame prompts -> two spoken lines per shot
    POST /frame-slice/ai/sfx      + frame prompts -> two sound effect prompts per shot, in the video's look

Nothing here is tied to one art style. Two choices from the user shape every prompt:

  look    "illustrated" (flat collage, icons, visual metaphors) or "realistic" (real people,
          places and objects). It switches the style vocabulary, never the universal rules.
  format  "narrated" (a narrator speaks over the picture), "presenter" (one character
          speaks to camera now and then) or "dialogue" (characters speak, cutting between
          them). It decides which shots are `speaking`.

Every shot has a `kind`:
  speaking  a character on screen says the lines (`voice` = that character); contained
            performance, because speech and big movement in one clip is what breaks;
  action    people or objects do something visible, a narrator speaks over it;
  visual    the topic itself shown (a product, place, process, an in-scene screen).
Shots of different kinds are cut between, so the video is not one person talking.

Universal rules (every look): short exact asset names that the frames repeat word for word,
one rigid design per asset, every asset already in the start frame, contrasting backgrounds.
Quality also comes from schema-constrained output, checks on the answer, one retry that names
the problems, and a worked example per look.

503 = no OpenAI key on this machine, 502 = the model call failed or kept returning
unusable output, 422 = bad input (for example frames requested before a script).
"""
from __future__ import annotations

import json
import math
import os
import re
from typing import Callable, Literal, NamedTuple

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, model_validator

from app.paths import REPO_ROOT
from bench import h3_three_frame_pipeline as h3

router = APIRouter(prefix="/frame-slice/ai", tags=["Frame slice AI"])

MODEL = os.environ.get("ATLAS_FRAME_SLICE_LLM", "gpt-5.5")
REASONING = os.environ.get("ATLAS_FRAME_SLICE_REASONING", "medium")
EXAMPLE = REPO_ROOT / "bench" / "examples" / "h3_vox_phishing_example.json"

# One shot is two clips of `clip_seconds` each (5 by default); a spoken line must fit inside its clip.
# Measured on the GPU box: a character's lip-synced line runs about 2 words a second, so at 5 s a 10-word line
# already fills the whole clip (speech ends at 5.04 s of 5.17 s) and is the hard ceiling.
SPEECH_WORDS_PER_SECOND = 2.0
# The narrator's takes are not lip-synced, so they only have to fit the clip: a take starts NARRATOR_LEAD in and
# leaves NARRATOR_TAIL at the end (4.2 s of speech room at 5 s). The calm narrator reads about 2.5 words a
# second, so filling that room needs no speeding up.
NARRATOR_WORDS_PER_SECOND = 2.5


class LineBudget(NamedTuple):
    """How many words a spoken line may have in a clip of a given length (`min` to `max`; `ask` is what the
    model is told to aim for). At the default 5 s: characters 7 to 10 (ask 8 to 10), narrator 8 to 11 (ask 9 to 11)."""
    seconds: int
    char_min: int
    char_max: int
    narr_min: int
    narr_max: int

    @property
    def char_ask(self) -> str:
        return f"{self.char_max - 2} to {self.char_max}"

    @property
    def narr_ask(self) -> str:
        return f"{self.narr_max - 2} to {self.narr_max}"

    @property
    def narr_spoken(self) -> int:
        """Whole seconds of speech the narrator's words fill."""
        return round(self.seconds - h3.NARRATOR_LEAD - h3.NARRATOR_TAIL)


def _budget(seconds: int = h3.DEFAULT_CLIP_SECONDS) -> LineBudget:
    char_max = math.floor(SPEECH_WORDS_PER_SECOND * seconds)
    room = seconds - h3.NARRATOR_LEAD - h3.NARRATOR_TAIL
    narr_max = math.floor(NARRATOR_WORDS_PER_SECOND * room + 0.5)
    return LineBudget(seconds, char_max - 3, char_max, narr_max - 3, narr_max)


def _timed(text: str, seconds: int) -> str:
    """Fills a prompt's [[CLIP]] (one clip) and [[SHOT]] (a shot: two clips) with the project's clip length."""
    return text.replace("[[CLIP]]", str(seconds)).replace("[[SHOT]]", str(2 * seconds))


NARRATOR = "narrator"
KINDS = ("speaking", "action", "visual")
Look = Literal["illustrated", "realistic", "slides"]
Format = Literal["narrated", "presenter", "dialogue"]
MAX_SPEAKING_SHARE = 0.6            # a presenter/dialogue video is not one person talking


# ------------------------------------------------------------------ models
class LibraryChar(BaseModel):
    """A real person from the character library, cast by the user: their photograph is attached to the
    start frames, so the model only writes where they stand and what they do."""
    name: str = Field(min_length=1, max_length=30)
    description: str = Field(default="", max_length=600)


class Brief(BaseModel):
    brief: str = Field(min_length=10, max_length=4000)   # what the video is about and should explain
    audience: str = Field(default="", max_length=300)
    language: str = Field(default="English", max_length=40)
    look: Look = "illustrated"
    format: Format = "narrated"
    characters: list[LibraryChar] = Field(default_factory=list, max_length=3)   # library cast; empty = AI-drawn cast
    clip_seconds: int = Field(default=h3.DEFAULT_CLIP_SECONDS, ge=h3.MIN_CLIP_SECONDS, le=h3.MAX_CLIP_SECONDS)   # a shot is two clips

    @model_validator(mode="after")
    def _a_presentation_has_one_presenter(self):
        """A 'slides' video is a deck explained by one presenter from the library: the format is fixed."""
        if self.look == "slides":
            if len(self.characters) != 1:
                raise ValueError("a presentation needs exactly one presenter from the character library")
            self.format = "presenter"
        return self


class Shot(BaseModel):
    id: str
    title: str = ""
    beat: str = ""
    kind: Literal["speaking", "action", "visual"] = "action"
    voice: str = NARRATOR              # who says the lines: the narrator, or the speaking character
    motion_a: str = ""
    motion_b: str = ""
    line_a: str = ""                 # the lines the shot has now (used as fixed context by narrator_only)
    line_b: str = ""


class CastMember(BaseModel):
    name: str
    role: str = ""


class ScriptIn(Brief):
    scenes: int = Field(default=5, ge=1, le=8)             # chapters of the video
    shots_per_scene: int = Field(default=3, ge=1, le=5)    # 10 s shots per chapter


class StyleIn(Brief):
    visual_style: str = Field(default="", max_length=600)  # optional extra direction for the look
    shots: list[Shot] = []                                 # the script, when there is one
    cast: list[CastMember] = []                            # recurring characters the script defined


class FramesIn(Brief):
    style: str = Field(min_length=1)
    sheet: dict
    shots: list[Shot] = Field(min_length=1)


class LinesIn(Brief):
    shots: list[Shot] = Field(min_length=1)
    # Write only the narrator's lines. A character's lines are already inside lip-synced clips, so they are kept
    # as they are and only shown to the model so the narration still connects to them.
    narrator_only: bool = False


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
    and on failure ask again with the problems spelled out."""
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
    lines = [f"Video brief: {b.brief.strip()}", f"Language of all spoken lines: {b.language.strip() or 'English'}",
             f"Look: {b.look}", "Format: a presentation (every shot is one slide, explained by the presenter)"
             if b.look == "slides" else f"Format: {FORMAT_NAME[b.format]}"]
    if b.audience.strip():
        lines.append(f"Audience: {b.audience.strip()}")
    if b.characters:
        lines.append("Cast (fixed: real people the user chose from a photo library; use exactly these names and no "
                     "other characters):\n" + "\n".join(f"- {c.name}: {c.description.strip()}" for c in b.characters))
    return "\n".join(lines)


LIBRARY_RULES = """
The cast is fixed: real people whose photographs are attached to every start frame, so each one's face, hair, build
and clothes are already defined by their photo. Never describe a cast member's face, hair or clothing, and never
change what they wear. Write only where they stand or sit, their pose, gesture, expression and what they do."""


def _library_names(b: Brief) -> list[str]:
    return [c.name.strip() for c in b.characters]


def _example() -> dict:
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def _words(text: str) -> int:
    return len(text.split())


# Thai is written without spaces between words, so counting space-separated tokens reads a whole sentence as
# one word. A spoken line's length is measured in word-equivalents instead: a spaced token is one word, and a
# run of Thai letters counts as however many English words take the same time to say.
THAI_CHARS_PER_WORD = 5.0
_THAI_LETTER = re.compile(r"[\u0E01-\u0E5B]")
_THAI_RUN = re.compile(r"[\u0E00-\u0E7F]+")


def _spoken_words(text: str) -> int:
    thai = len(_THAI_LETTER.findall(text))
    return round(thai / THAI_CHARS_PER_WORD) + len(_THAI_RUN.sub(" ", text).split())


def _length_note(language: str, budget: LineBudget = _budget()) -> str:
    """Thai lines are asked for in letters, since the model cannot count words that have no spaces."""
    if not _THAI_LETTER.search(language) and language.strip().lower() not in ("thai", "ไทย"):
        return ""
    c = THAI_CHARS_PER_WORD
    return (f"\nThai has no spaces between words, so the length of a line is counted in Thai letters (vowel and tone "
            f"marks included, spaces and punctuation not): a NARRATOR line is {round(c * budget.narr_min)} to "
            f"{round(c * budget.narr_max)} letters (aim for {round(c * (budget.narr_max - 2))} to "
            f"{round(c * budget.narr_max)}), a line spoken by a character is {round(c * budget.char_min)} to "
            f"{round(c * budget.char_max)} letters (aim for {round(c * (budget.char_max - 2))} to "
            f"{round(c * budget.char_max)}). This replaces the word counts above. Count the letters.\n")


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


def _character_name(text: str) -> str:
    return re.split(r"[:,]", text, maxsplit=1)[0].strip()


def _asset_phrases(sheet: dict, library: list[str] = ()) -> dict[str, str]:
    """asset key (what the model lists in `uses`) -> the normalised phrase its start frame must contain.
    `library` names are real people from the character library: they are assets too, known by name."""
    out = {}
    for name in library:
        out[name] = _norm(name)
    for c in sheet.get("characters", []):
        name = _character_name(c)
        out[name] = _norm(name)
    for p in sheet.get("props", []):
        out[p] = _norm(p)
    return out


def _require_ids(got: list[dict], want: list[str], what: str) -> list[str]:
    ids = [g.get("id") for g in got]
    if ids != want:
        return [f"{what}: return exactly these ids in this order: {want}; you returned {ids}"]
    return []


# ------------------------------------------------------------------ per-look and per-format wording
FORMAT_NAME = {
    "narrated": "narrated (a narrator speaks over every shot; nobody speaks on screen)",
    "presenter": "presenter (one character speaks to camera in some shots; the other shots show action and visuals)",
    "dialogue": "dialogue (characters speak to each other, cutting between speakers; other shots show action and visuals)",
}

FORMAT_RULES = {
    "narrated": "No shot is `speaking`: every shot is `action` or `visual`, spoken over by the narrator.",
    "presenter": """Exactly one on-screen speaker (the presenter), who is part of the cast. Some shots are `speaking`: the
  presenter says the lines to camera. The shots in between are `action` or `visual` and are voiced by the narrator
  (or just show the presenter doing something). Open with a speaking shot and close with one. Never make every shot
  speaking: at least 40% of the shots are action or visual, so the video moves.""",
    "dialogue": """Two or three on-screen speakers, all part of the cast. Speaking shots alternate between speakers like a film
  conversation (shot, reverse shot); in one speaking shot only ONE character talks, the other may be in frame
  listening. Their lines answer each other. Between conversational beats cut to an `action` or `visual` shot
  that shows what is being talked about. At least 40% of the shots are action or visual, so the video moves.""",
}

KIND_RULES = """Every shot has a kind:
- speaking: a cast member on screen says the lines. The performance is contained: the speaker stays in place,
  framed from the waist up, facing the camera (or the other person), with small gestures, nods and expressions.
  Speech and big movement never happen in the same shot.
- action: people or objects do something clearly visible that illustrates the idea: walking somewhere, handling or
  demonstrating something, a process happening. Big, readable movement is welcome here. Voiced by the narrator.
- visual: the topic itself shown, with or without a person: a product, place, process, diagram-like scene, or a
  screen or board inside the scene showing a picture. Voiced by the narrator."""

SCRIPT_LOOK = {
    "illustrated": """- Plan the visuals as simple, readable illustrations: icons, shapes and characters. A visual metaphor is welcome
  (a clock for pressure, a shield for safety) as long as it keeps one meaning across the video.
- Illustrations contain no readable text, letters, numbers or logos: ideas are carried by icons, shapes,
  characters and motion. Never plan a shot that depends on writing.""",
    "realistic": """- Plan real-world footage: real people, real places and real objects, shown literally. Illustrate an idea by
  showing the thing itself (the product, the process, the place) or a person doing it, not by symbols or icons.
- Physical action is encouraged: people walking, handling objects, pointing, demonstrating, working. Keep each
  shot's action simple enough to happen in [[CLIP]] seconds.
- Nothing shows readable text, numbers or logos: screens, boards and papers in the scene stay blank or show a plain
  colour or an abstract or photographic image. Never plan a shot that depends on writing.""",
}

SCRIPT_SYSTEM = """You are the story editor for short explainer videos made from a sequence of shots.
Every shot is [[SHOT]] seconds: a still image that animates through one action, with one spoken line per [[CLIP]] seconds.
Your job is the cast and the shot list: who is in the video, what each shot teaches, and what the viewer sees.

Rules:
- The video TEACHES. Every shot carries one clear idea, fact or step that serves the brief; the picture illustrates
  that idea, never decorates. Speakers state ideas; they do not describe what is on screen.
- Shot 1 opens with a hook that makes the viewer care; the last shot closes with a concrete takeaway the
  viewer can act on. In between, ideas build in a logical order and each shot hands over to the next.
- A chapter (scene) is one topic of the video; its shots go deeper step by step. Chapter order is the arc
  of the whole video.
- A beat is 2 or 3 sentences: first the idea being taught, then what the shot shows to carry it (people, objects,
  the visible action). Keep visuals simple: at most three things on screen, one clear action.
- Plan the visuals around a few simple, rigid objects that always keep the same shape. Show change by moving,
  growing, shrinking, tilting, glowing or changing colour - never by turning one object into a different one.
- The cast is the small set of recurring characters (at most three), each with a one-word name and a one-line role.
  Anyone who speaks on screen is in the cast. Give a character only when the story needs one.
- Be accurate. Do not invent statistics or claims the brief does not support.
- Shot titles are 2 to 5 words, like a slide heading.
"""


SLIDES_SCRIPT_SYSTEM = """You are the story editor for short presentation videos. Every shot is ONE slide, shown for [[SHOT]] seconds, while
the presenter (a real person, shown chest-up in a round bubble in the bottom-right corner) explains it: two spoken lines
per slide, one per [[CLIP]] seconds. An image model draws each slide, text included; the video model only animates the
presenter speaking and one highlight on the slide. Your job is the slide list: a title and a beat for each.

Rules:
- The presentation TEACHES. Every slide carries one clear idea, fact or step that serves the brief. Slide 1 opens with
  a hook or title slide that makes the viewer care; the last slide closes with a concrete takeaway. In between, ideas
  build in a logical order. A chapter (scene) is one topic; its slides go deeper step by step.
- A beat is 2 to 4 sentences: first the idea being taught; then what the slide shows, with the EXACT on-slide text in
  single quotes: a short headline, plus a big number with a caption, or two to four short bullet lines (at most 6 words
  each), or the labels of a simple chart or diagram; then the one highlight the presenter points out while
  speaking: a circle drawn round an item, an arrow pointing to an element, an underline, or a box round a line.
- Slides carry few words: big numbers and short phrases, never paragraphs. One clear layout per slide: a title, a big
  number with a chart, a short list, a two-column comparison, or a diagram of at most three boxes.
- Use only facts and numbers the brief gives you. Never invent statistics, names or claims.
- The cast is only the presenter you are given. Every shot is `speaking` and its `speaker` is the presenter.
- Shot titles are 2 to 5 words, like a slide heading."""


def _script_system(look: str, fmt: str, library: bool = False, seconds: int = h3.DEFAULT_CLIP_SECONDS) -> str:
    if look == "slides":
        return _timed(SLIDES_SCRIPT_SYSTEM + "\n\nFor each shot return `kind` \"speaking\" and `speaker`: the presenter's name.", seconds)
    return _timed(SCRIPT_SYSTEM + SCRIPT_LOOK[look] + ("\n" + LIBRARY_RULES if library else "")
                  + "\n\n" + KIND_RULES + "\n\nFormat rules:\n  " + FORMAT_RULES[fmt]
                  + "\n\nFor each shot return `kind` and `speaker`: the cast member's name for a speaking shot, \"\" otherwise.", seconds)


def _script_schema() -> dict:
    return _obj(cast=_arr(_obj(name=_STR, role=_STR)),
                chapters=_arr(_obj(name=_STR, shots=_arr(_obj(
                    title=_STR, beat=_STR, kind={"type": "string", "enum": list(KINDS)}, speaker=_STR)))))


SCRIPT_SAMPLE_REALISTIC = [
    {"title": "Open with a purpose", "kind": "speaking",
     "beat": "A meeting needs one clear purpose before it starts. Priya, centered at her desk, says it to camera."},
    {"title": "Walk to the board", "kind": "action",
     "beat": "Writing the decision down keeps everyone aligned. Priya crosses the room to a whiteboard and turns to the team."},
    {"title": "The agenda", "kind": "visual",
     "beat": "A short agenda keeps the meeting on time. The camera pushes in on a laptop, a mug and notebooks on the desk."},
]


SCRIPT_SAMPLE_SLIDES = [
    {"title": "Q3 sales results", "kind": "speaking",
     "beat": "Sales grew strongly last quarter. The slide shows the headline 'Q3 Sales Results', a big '73%' captioned "
             "'growth vs Q2' and a bar chart with bars 'Jul', 'Aug', 'Sep'. The presenter circles the 73%."},
    {"title": "Where it came from", "kind": "speaking",
     "beat": "September drove most of the growth. The slide repeats the chart under the headline 'September Led'. "
             "An arrow points to the tallest bar, 'Sep'."},
]


def _script_sample(look: str) -> list[dict]:
    if look == "slides":
        return SCRIPT_SAMPLE_SLIDES
    if look == "realistic":
        return SCRIPT_SAMPLE_REALISTIC
    return [{"title": s["title"], "kind": "action", "beat": s["motion_a"] + " " + s["motion_b"]}
            for s in _example()["scenes"][:3]]


@router.post("/script")
def write_script(body: ScriptIn) -> dict:
    library = {_norm(n) for n in _library_names(body)}
    if body.characters and body.format == "dialogue" and len(library) < 2:
        raise HTTPException(422, "a dialogue needs at least two characters from the library")
    n = body.scenes * body.shots_per_scene
    if body.format == "dialogue" and math.floor(n * MAX_SPEAKING_SHARE) < 2:
        raise HTTPException(422, "a dialogue needs at least 4 shots: two characters speak, and at most 60% of the shots may be speaking")
    user = (f"{_brief_block(body)}\n\nWrite {body.scenes} chapters of exactly {body.shots_per_scene} shots each "
            f"({n} shots of {2 * body.clip_seconds} seconds, {n * 2 * body.clip_seconds} seconds in total).\n"
            "For orientation only, this is the kind of titles, kinds and beats a finished shot list ends up with "
            f"(a different topic; never reuse its content):\n{json.dumps(_script_sample(body.look), indent=1)}")

    def check(data: dict) -> dict:
        chapters, problems = data.get("chapters", []), []
        cast = [c["name"].strip() for c in data.get("cast", []) if c["name"].strip()]
        names = {_norm(c) for c in cast}
        if len(cast) > 3:
            problems.append("the cast has at most 3 characters")
        if library:
            problems += [f"cast member {c!r} is not one of the given characters: use only " + ", ".join(_library_names(body))
                         for c in cast if _norm(c) not in library]
        if len(chapters) != body.scenes:
            problems.append(f"need exactly {body.scenes} chapters, got {len(chapters)}")
        speaking = []
        for ci, ch in enumerate(chapters, 1):
            if len(ch["shots"]) != body.shots_per_scene:
                problems.append(f"chapter {ci} needs exactly {body.shots_per_scene} shots, got {len(ch['shots'])}")
            for si, s in enumerate(ch["shots"], 1):
                where = f"chapter {ci} shot {si}"
                if not s["title"].strip() or not s["beat"].strip():
                    problems.append(f"{where} has an empty title or beat")
                if s["kind"] == "speaking":
                    speaking.append(s["speaker"].strip())
                    if _norm(s["speaker"]) not in names:
                        problems.append(f"{where} is speaking but its speaker {s['speaker']!r} is not in the cast")
                elif s["speaker"].strip():
                    problems.append(f"{where} is {s['kind']}: speaker must be empty")
        total = sum(len(ch["shots"]) for ch in chapters)
        if body.look == "slides":
            if len(speaking) != total:
                problems.append("every shot is a slide spoken by the presenter: kind must be speaking for all of them")
        elif body.format == "narrated" and speaking:
            problems.append("format is narrated: no shot may be speaking")
        if body.look != "slides" and body.format != "narrated":
            if not speaking:
                problems.append(f"format is {body.format}: some shots must be speaking")
            if total > 1 and len(speaking) > max(1, math.floor(total * MAX_SPEAKING_SHARE)):
                problems.append(f"too many speaking shots ({len(speaking)} of {total}): at least 40% must be action or visual")
        if body.format == "presenter" and len({_norm(x) for x in speaking}) > 1:
            problems.append("format is presenter: exactly one character speaks")
        if body.format == "dialogue" and len({_norm(x) for x in speaking}) < 2:
            problems.append("format is dialogue: at least two different characters must speak")
        if problems:
            raise ValueError("\n".join(problems))
        roles = {_norm(c["name"]): c["role"].strip() for c in data["cast"]}
        names = _library_names(body) or [c["name"].strip() for c in data["cast"]]
        return {
            "cast": [{"name": n, "role": roles.get(_norm(n), "")} for n in names],
            "scenes": [{"id": _shot_id(ci, si), "title": f"S{ci}: {s['title'].strip()}", "beat": s["beat"].strip(),
                        "kind": s["kind"], "voice": s["speaker"].strip() if s["kind"] == "speaking" else NARRATOR}
                       for ci, ch in enumerate(chapters, 1) for si, s in enumerate(ch["shots"], 1)]}

    return _generate(_script_system(body.look, body.format, bool(library), body.clip_seconds), user, "shot_list", _script_schema(), check, attempts=3)


# ------------------------------------------------------------------ 2. style + style sheet
STYLE_COMMON_HEAD = """You are the art director for a short video. You define the look once, so that every image generated
later (by an image model) belongs to the same world. You return a style paragraph and a style sheet.
"""

STYLE_LOOK = {
    "illustrated": """1. style: one paragraph appended to EVERY image prompt. Name the medium and technique, the line quality, the fill
   style, the palette in plain colour words, the texture, how characters are drawn, and end with the rules:
   no photorealism, no readable text, letters, numbers or logos anywhere (use icons and shapes), and "keep the
   same character and prop designs in every frame".
2. sheet: the content of one reference page that every start frame is generated from.
   - palette: the named hex colours of the look (5 to 7), plus background tints, texture and edge treatment.
   - characters: the recurring cast, each written "Name: description" (a one-word name, a colon), then
     age/role, hair, clothing with colours, skin tone, face style and one distinctive trait. Detailed enough that an
     illustrator draws the same person every time. A creature or mascot counts as a character.
   - props: 6 to 10 objects or icons the video's shots actually use. Each prop is ONE rigid object with one fixed
     shape: "an envelope icon with a red exclamation badge", "a teal shield with a white check mark". Write each as
     a short noun phrase of at most 12 words (article, object, its colour, its one identifying detail), no
     explanations and no "used for". A prop never changes into another object, has no moving parts and carries no
     text. Make the silhouettes clearly different from each other. Frame prompts will repeat these exact words.
   - backgrounds: 4 to 6 flat settings or tints (with texture), distinct enough to separate chapters. Describe each
     purely visually (colour, texture, simple shapes), like "solid yellow with a soft paper texture". Never name a
     background after a chapter or purpose: the image model would take it literally.""",
    "realistic": """1. style: one paragraph appended to EVERY image prompt. Name the photographic look: a photorealistic cinematic
   video frame, lens and depth of field, lighting, colour grade, how skin, fabric and materials look. End with the
   rules: no text, letters, numbers or logos anywhere (screens and boards stay blank or show a plain colour or an
   abstract image), and "keep the same people, clothing and objects in every frame".
2. sheet: the content of one reference page that every start frame is generated from.
   - palette: the colour grade, the wardrobe colours and the light quality, as named colours (hex is fine).
   - characters: the recurring cast, each written "Name: description" (a one-word name, a colon), then age, build,
     hair, skin tone, clothing with colours, one distinctive detail and their usual expression. Detailed enough that
     the same person is drawn in every frame.
   - props: 5 to 10 real objects the video's shots actually use. Each prop is ONE rigid object with one fixed design:
     "a silver laptop, open, screen glowing plain white". Write each as a short noun phrase of at most 12 words
     (article, object, its colour or material, its one identifying detail), no explanations. A prop never turns
     into another object and carries no text. Make the objects clearly different from each other.
   - backgrounds: 2 to 5 real locations or settings, each a short visual description (place, light, key furniture),
     like "a quiet meeting room with a long light-oak table and a gray wall". Distinct from each other. Never name
     a background after a chapter or purpose.""",
}

STYLE_LOOK["slides"] = """1. style: one paragraph appended to EVERY image prompt. Name the design: a clean modern presentation slide, flat vector,
   the type (bold geometric sans-serif headlines, regular body text), the palette in plain colour words, generous
   margins, strong contrast between text and background, how charts and icons are drawn, how a highlight looks (a
   hand-drawn circle, an arrow, an underline, a box), and end with the rules: slide text is crisp, correctly spelled
   and only what the scene gives, no logos, no watermark, and "keep the same design, type and palette on every slide".
2. sheet: the content of one design reference page that every start frame is generated from.
   - palette: the named hex colours of the deck (5 to 7): background, title bar, text, two accents, the highlight
     colour, a light gray for dimmed text.
   - characters: ALWAYS an empty list. The presenter is a real photograph added later; the page shows no people.
   - props: 5 to 8 reusable slide elements, each ONE short noun phrase of at most 12 words: chart styles, icons, boxes,
     divider shapes, like "a flat bar chart with three navy bars" or "a rounded card with a navy number badge". No
     text on them.
   - backgrounds: 2 to 4 slide layouts, described purely visually, like "a white slide with a navy title bar across
     the top". Never name one after a chapter or purpose."""

STYLE_SLIDES_NO_PEOPLE = """
The presenter is a real person supplied as a photograph, so the sheet must NOT contain any people: return an empty
`characters` list, and never mention people, faces or clothing in the style paragraph or the palette."""

SLIDES_STYLE_EXAMPLE = {
    "style": ("Modern corporate presentation slide, flat vector design: bold geometric sans-serif headlines and regular "
              "body text in navy on a white background, a navy title bar, red and yellow accents, generous margins, flat "
              "charts with solid navy bars, highlights drawn as hand-drawn red circles and arrows. Slide text is crisp, "
              "correctly spelled and only what the scene gives; no logos, no watermark. Keep the same design, type and "
              "palette on every slide."),
    "sheet": {
        "palette": "Navy #1B2A49, white #FFFFFF, red #E63946, yellow #FFD60A, light gray #D9DEE7. Flat fills, no gradients.",
        "characters": [],
        "props": ["a flat bar chart with three navy bars", "a rounded card with a navy number badge",
                  "a numbered list with round navy badges", "a thin navy divider line"],
        "backgrounds": ["a white slide with a navy title bar across the top",
                        "a full navy slide with a yellow triangle in the top-right corner"],
    },
}

STYLE_COMMON_TAIL = """
Everything must fit the topic and the audience. The characters are exactly the cast you are given (keep each name
exactly), and a character who speaks on screen must be in the sheet. Do not copy the worked example's cast or props;
match its level of detail. Visual direction from the user always wins over the default look."""

DEFAULT_DIRECTION = {
    "illustrated": ("Vox-style flat editorial mixed-media collage animation: warm cream paper base, thick ink-black "
                    "outlines, flat fills, cutout paper characters, halftone dot shadows, doodle accents"),
    "slides": ("clean modern corporate presentation: flat vector slides, navy and white with red and yellow accents, bold "
               "sans-serif type, generous spacing, high contrast"),
    "realistic": ("photorealistic cinematic corporate video: natural soft daylight, shallow depth of field, clean "
                  "modern settings, neutral warm colour grade, natural skin texture"),
}

REALISTIC_STYLE_EXAMPLE = {
    "style": ("Photorealistic cinematic video frame, shot on a full-frame camera with a 35mm lens and shallow depth of "
              "field, soft natural window daylight, warm neutral colour grade with gentle contrast, natural skin texture "
              "and real fabric and material detail. No text, letters, numbers or logos anywhere: screens and boards stay "
              "blank or show a calm plain colour or abstract image. Keep the same people, clothing and objects in every frame."),
    "sheet": {
        "palette": ("Warm neutral grade: soft white #F4F1EC, light oak #C9A878, slate gray #5C6670, deep navy #1F2A44, one "
                    "teal accent #2A8C8C. Soft daylight from large windows, gentle shadows."),
        "characters": [
            "Priya: a woman in her early 30s, medium build, shoulder-length straight black hair, warm brown skin, navy "
            "blazer over a white shirt, small gold stud earrings, a teal lanyard, calm confident expression",
            "Daniel: a man in his late 40s, tall, short salt-and-pepper hair and a trimmed beard, light tan skin, gray "
            "sweater over a collared shirt, thin black glasses, friendly attentive expression",
        ],
        "props": [
            "a silver laptop, open, screen glowing plain white",
            "a large wall-mounted whiteboard, clean and empty",
            "a white ceramic coffee mug, steaming",
            "a stack of three closed notebooks, navy covers",
            "a wall-mounted screen showing a calm abstract blue gradient",
            "a small green plant in a white pot",
        ],
        "backgrounds": [
            "a bright modern open office with large windows and light oak desks, soft daylight",
            "a quiet meeting room with a long light-oak table and a plain gray wall",
        ],
    },
}


STYLE_LIBRARY = """
The characters are real people supplied as photographs, so the sheet must NOT contain any: return an empty
`characters` list. Their clothing is fixed by their photos (described in the cast list): build the palette's wardrobe
colours from it, and choose backgrounds and props that contrast with what they wear. The sheet shows props,
backgrounds and the palette only. Never mention people, faces, clothing or wardrobe in the style paragraph or the
palette (the sheet image would then draw people on it): write colours only as colours, and describe materials and
light, not wearers. This overrides the ending rule above: the style paragraph ends with "keep the same objects in
every frame" (no people, no clothing)."""


def _style_system(look: str, library: bool = False) -> str:
    people = STYLE_SLIDES_NO_PEOPLE if look == "slides" else STYLE_LIBRARY if library else ""
    return STYLE_COMMON_HEAD + STYLE_LOOK[look] + people + STYLE_COMMON_TAIL


def _style_schema() -> dict:
    return _obj(style=_STR, sheet=_obj(palette=_STR, characters=_arr(_STR), props=_arr(_STR), backgrounds=_arr(_STR)))


def _cast_names(body: StyleIn) -> list[str]:
    """The characters the sheet must contain: the script's cast, plus anyone who speaks."""
    names = [c.name.strip() for c in body.cast if c.name.strip()]
    for s in body.shots:
        if s.kind == "speaking" and s.voice.strip() and _norm(s.voice) not in {_norm(n) for n in names}:
            names.append(s.voice.strip())
    return names


@router.post("/style")
def write_style(body: StyleIn) -> dict:
    library = bool(body.characters)
    cast = _library_names(body) if library else _cast_names(body)
    shots = [{"title": s.title, "kind": s.kind, "beat": s.beat} for s in body.shots]
    direction = body.visual_style.strip() or DEFAULT_DIRECTION[body.look]
    example = (_example() if body.look == "illustrated" else SLIDES_STYLE_EXAMPLE if body.look == "slides"
               else REALISTIC_STYLE_EXAMPLE)
    if library and body.look != "slides":
        example = {"style": example["style"].replace("the same people, clothing and objects", "the same objects"),
                   "sheet": {**example["sheet"], "characters": [],
                             "palette": re.sub(r"[^.]*\b(wardrobe|clothing)\b[^.]*\.\s*", "", example["sheet"]["palette"])}}
    roles = {c.name.strip(): c.role.strip() for c in body.cast}
    topic = ("phishing emails" if body.look == "illustrated" else "quarterly sales results" if body.look == "slides"
             else "running good meetings")
    user = (f"{_brief_block(body)}\n\nVisual direction: {direction}\n\n"
            + ("Cast (the sheet's characters, exactly these names):\n"
               + "\n".join(f"- {n}" + (f": {roles[n]}" if roles.get(n) else "") for n in cast) + "\n\n"
               if cast and not library else "")
            + (f"Shot list the visuals must serve (props and settings should cover what these beats show):\n"
               f"{json.dumps(shots, indent=1)}\n\n" if shots else "")
            + f"Worked example of the required level of detail (a different video, about {topic}):\n"
            + json.dumps({"style": example["style"], "sheet": example["sheet"]}, indent=1, ensure_ascii=False))

    def check(data: dict) -> dict:
        sheet = data["sheet"]
        try:
            h3.validate_sheet(sheet)
        except ValueError as exc:
            raise ValueError(str(exc))
        problems = []
        if not data["style"].strip():
            problems.append("style is empty")
        if library and sheet["characters"]:
            problems.append("characters must be an empty list: the cast are real photographs, not drawn on the sheet")
        if len(sheet["characters"]) > 3:
            problems.append("at most 3 characters")
        for c in sheet["characters"]:
            if not re.match(r"^[^:,]{1,30}[:,]", c):
                problems.append(f"character must start with its name followed by ':': {c[:60]!r}")
        have = {_norm(_character_name(c)) for c in sheet["characters"]}
        for n in ([] if library else cast):
            if _norm(n) not in have:
                problems.append(f"the sheet has no character named {n!r}; the cast must appear exactly")
        for p in sheet["props"]:
            if _words(p) > PROP_WORDS_MAX:
                problems.append(f"prop is too long ({_words(p)} words, at most 12): {p[:80]!r}")
        if len(sheet["props"]) > 10:
            problems.append("at most 10 props")
        if not sheet["props"] or not sheet["backgrounds"] or not sheet["palette"].strip():
            problems.append("palette, props and backgrounds must all be filled in")
        if problems:
            raise ValueError("\n".join(problems))
        return {"style": data["style"].strip(), "sheet": sheet}

    return _generate(_style_system(body.look, library), user, "style_sheet", _style_schema(), check, attempts=3)


# ------------------------------------------------------------------ 3. frame prompts
FRAMES_CORE = """You write the image and motion prompts for animation shots. For each shot there are three frames generated in
order by an image model, then two video clips (start to middle, middle to end), each [[CLIP]] seconds, generated from those
frames:
  start  - the opening frame, generated from the style sheet image;
  middle - an EDIT of the start frame;
  end    - an EDIT of the middle frame.
The video model then animates between consecutive frames, so the frames must differ visibly and the motion text
must describe exactly that difference.

Rules:
- ASSETS. The style sheet is an image with no labels; the image model finds an asset on it only by the words you
  use. So `uses` lists the sheet assets this shot contains (at most 4), and the start frame writes each one with
  EXACTLY the sheet's words: a character by its name, a prop by its full description verbatim. Draw nothing that is
  not in `uses`: no other character, creature, object or icon, not even small decorations.
- The image model sees the style sheet ONLY when it draws the start frame; middle and end are edits of the
  previous frame image. So every asset the shot needs must already be in start - an object that "appears later"
  starts small, dim or at the edge of the frame and grows, moves or brightens into view. Never introduce a new
  asset in middle or end.
- Pick the background so it contrasts with every asset in the shot. An asset keeps its sheet colours, so never put
  a yellow asset on a yellow background, a gray one on gray, and so on: it would dissolve into it.
- An asset keeps one rigid design in every frame. Change it only by moving, resizing, tilting, glowing, tinting or
  posing it - never redraw it as a different object, never split or merge assets.
- start describes the whole composition once: the background (one of the sheet's backgrounds, described by its look
  only, never by a label), then each asset in `uses` with the exact sheet words, where it sits in the frame and its
  pose. Wide or medium shot, simple: at most three main things on screen.
- middle and end begin with "Same background" / "Same scene" and say only what changed: positions, poses, sizes,
  tints, expressions. Refer to each asset by the same words you used in start (a short form is fine); they contain
  only assets from `uses`. The change between frames must be big enough to see at thumbnail size, and it must carry
  the shot's teaching beat - the viewer should understand the idea from the frames alone.
- Keep one action per half.
- motion_a is one sentence (under 28 words) of visible movement from start to middle; motion_b from middle to end.
  Use concrete verbs for what moves. Describe motion, not mood.
- Never ask for text, letters, numbers, labels, captions, logos or writing on screen. Never mention camera cuts.
- Leave the bottom of the frame quiet (subtitles go there).
Return one entry per shot, in the order and with the ids given."""

FRAMES_LOOK = {
    "illustrated": """
Look: illustrated. Props are flat icons or simple objects; show ideas with icons, shapes, colour and expressions.""",
    "realistic": """
Look: realistic. Describe real, physical scenes: the place, the light, the framing (medium shot, close-up, wide shot),
people's posture and expression, real objects. Every asset is photographed, not drawn. Movement must be physically
plausible within [[CLIP]] seconds: a person walks a few steps, turns, raises a hand, picks something up; a camera pushes in
slowly. Keep the camera locked unless the shot is a deliberate slow push-in.""",
}

SLIDES_FRAMES_SYSTEM = """You write the image and motion prompts for presentation slides. Each shot is ONE slide, made as three frames by
an image model, in order, then two video clips (start to middle, middle to end) of [[CLIP]] seconds each:
  start  - the finished slide, drawn from the style sheet (design only) and a photo of the presenter;
  middle - an EDIT of start: the same slide with ONE change;
  end    - an EDIT of middle: the same slide with the next change.
The image model draws the slide's text, so the text is exact. The video model then animates between the frames: the
presenter speaking, and the change on the slide. The pipeline adds the presenter in a round bubble at the bottom
right of every frame: never describe the presenter, the bubble or anyone's look.

Rules:
- start describes the whole slide: the layout (one of the sheet's backgrounds, described by its look), then EVERY text
  item in single quotes, spelled exactly as it must appear (headline, numbers, captions, bullet lines, chart labels),
  and where each sits. Few words, large type. Keep the lower-right corner empty: the bubble sits there. `uses` lists
  the sheet elements that are visible in start (a chart, cards, a list), with the sheet's exact words; it may be empty.
- middle and end begin with "Same slide" and say only the change. The text NEVER changes: do not reword, move,
  recolour or restyle it. Everything else stays exactly where it was.
- The change is one highlight the presenter points out: a hand-drawn circle or box drawn round an item, an arrow
  pointing to an element, an underline, or a callout fading in. Choose what fits what the slide teaches.
- An animation must APPEAR, DRAW or FADE IN PLACE. Never slide or sweep an element across text, never move text, and
  never turn one element into another: moving things over small text makes it smear in the video. To highlight the
  next item, fade out the previous mark and draw a new one at the next item rather than moving the old one.
- middle shows the first highlight; end shows the next one (the first fades, a second appears). Both must be
  clearly visible at thumbnail size.
- motion_a is one sentence (under 28 words) of the visible change on the slide from start to middle; motion_b from
  middle to end. Use concrete verbs: draws, fades in, fades out. Never mention the presenter.
- No logos and no text beyond what start lists.
Return one entry per shot, in the order and with the ids given."""

SLIDES_FRAMES_EXAMPLE = [
    {"id": "scene1_shot1", "title": "S1: Q3 sales results", "kind": "speaking", "voice": "Presenter",
     "uses": ["a flat bar chart with three navy bars"],
     "start": "A white slide with a navy title bar across the top. Title in the bar: 'Q3 Sales Results'. At the left a large "
              "number '73%' in navy with the caption 'growth vs Q2' below it. At the right of it a flat bar chart with three "
              "navy bars labelled 'Jul', 'Aug', 'Sep', rising in height. The lower-right corner is empty.",
     "middle": "Same slide. A red hand-drawn circle surrounds the number '73%'.",
     "end": "Same slide. The red circle is gone and a red arrow points from the number '73%' to the tallest bar, 'Sep'.",
     "motion_a": "A red hand-drawn circle is drawn around the number 73% on the slide.",
     "motion_b": "The circle fades out and a red arrow draws itself from the number 73% to the tallest bar."},
    {"id": "scene1_shot2", "title": "S1: Next steps", "kind": "speaking", "voice": "Presenter",
     "uses": ["a numbered list with round navy badges"],
     "start": "A white slide with a navy title bar across the top. Title in the bar: 'Next Steps'. Below it a numbered "
              "list with round navy badges and three lines: '1  Hire two sales reps', '2  Launch the partner program', "
              "'3  Expand to Asia'. All three lines are navy. The lower-right corner is empty.",
     "middle": "Same slide. A red hand-drawn box surrounds the line '2  Launch the partner program'.",
     "end": "Same slide. The red box around line 2 is gone and a red underline runs under the line '3  Expand to Asia'.",
     "motion_a": "A red hand-drawn box draws itself around the second list line.",
     "motion_b": "The box fades out and a red underline draws itself beneath the third list line."},
]

FRAMES_KIND = """
Shot kinds (each shot says which it is):
- speaking: the speaker (named in `voice`) talks for the whole shot and MUST be in `uses`. Frame them from the waist
  up, centered or in a clean third, facing the camera (or their listener in a dialogue, who may be in frame), mouth
  relaxed and closed in start. Middle and end change only small things: a hand gesture, a nod, a head tilt, raised
  eyebrows, a shift of weight. The speaker does NOT walk, turn away, leave the frame or handle new objects. motion_a
  and motion_b describe the gesture while speaking, e.g. "She raises one hand, palm up, while speaking to camera."
  Who they speak to follows the format: to camera in a presenter video; in a dialogue, to the other character (name
  them: "while speaking to Leo"), never "to camera" - the video model is also told they face their listener.
- action: bigger movement is welcome, but the end frame must be a believable result of the start frame within [[CLIP]] seconds.
- visual: the subject itself; people are optional. Movement can be an object moving, light changing, or a slow
  camera push-in expressed as a closer framing in middle and end."""

FRAMES_EXAMPLE = {
    "illustrated": [
        {"id": "scene1_shot1", "title": "S1: A message arrives", "kind": "action", "voice": "narrator",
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
        {"id": "scene2_shot1", "title": "S2: Check the sender", "kind": "action", "voice": "narrator",
         "uses": ["Mia", "a magnifying glass with a thick ink rim", "an envelope icon with a red exclamation badge"],
         "start": "Cream paper background with faint halftone dots. A large envelope icon with a red exclamation badge in the "
                  "center, a small blank sender badge on its corner. Mia stands on the left holding up a magnifying glass with "
                  "a thick ink rim, still away from the envelope.",
         "middle": "Same background. The magnifying glass is held over the sender badge, the badge is enlarged inside the lens, "
                   "Mia's eyebrows are raised.",
         "end": "Same scene. The magnifying glass fills the center, a red X doodle appears beside the envelope, Mia looks shocked.",
         "motion_a": "Mia sweeps the magnifying glass over the envelope's sender badge, which grows inside the lens.",
         "motion_b": "A red X pops up next to the envelope as Mia's eyes widen."},
        {"id": "scene4_shot1", "title": "S4: Hit report", "kind": "action", "voice": "narrator",
         "uses": ["a teal shield with a white check mark", "an envelope icon with a red exclamation badge", "a trash bin with a teal shield on it"],
         "start": "Soft sky blue paper with torn cream strips along the bottom. A teal shield with a white check mark sits on the "
                  "right, a plain cursor arrow beside it. An envelope icon with a red exclamation badge floats on the left. A "
                  "trash bin with a teal shield on it stands at the bottom right.",
         "middle": "Same background. The cursor arrow touches the teal shield, which glows, and the envelope icon lifts upward.",
         "end": "Same scene. The envelope icon has dropped into the trash bin and a teal check mark pops up above it.",
         "motion_a": "The cursor moves to the teal shield, which glows, and the envelope lifts up.",
         "motion_b": "The envelope flies into the bin and a teal check mark pops up."},
    ],
    "realistic": [
        {"id": "scene1_shot1", "title": "S1: Open with a purpose", "kind": "speaking", "voice": "Priya",
         "uses": ["Priya", "a wall-mounted screen showing a calm abstract blue gradient"],
         "start": "A bright modern open office with large windows and light oak desks, soft daylight. Medium shot from the waist "
                  "up. Priya stands centered facing the camera, relaxed, hands low, mouth closed, calm confident expression. "
                  "Behind her on the wall hangs a wall-mounted screen showing a calm abstract blue gradient.",
         "middle": "Same background and framing. Priya lifts one hand, palm up, in an open explaining gesture, eyebrows slightly "
                   "raised, head tilted a little.",
         "end": "Same scene. Priya brings both hands together at chest height and gives one small nod, warm engaged expression.",
         "motion_a": "Priya lifts one hand, palm up, in an open gesture while speaking to camera.",
         "motion_b": "She brings both hands together and nods once while speaking."},
        {"id": "scene1_shot2", "title": "S1: Walk to the board", "kind": "action", "voice": "narrator",
         "uses": ["Priya", "a large wall-mounted whiteboard, clean and empty"],
         "start": "A quiet meeting room with a long light-oak table and a plain gray wall. Wide shot. Priya stands beside the table on "
                  "the right, looking toward a large wall-mounted whiteboard, clean and empty, on the left wall.",
         "middle": "Same room. Priya has crossed halfway toward the whiteboard, mid-stride, her head turned toward it.",
         "end": "Same scene. Priya stands at the whiteboard with one hand raised toward it, her body turned partly toward the camera.",
         "motion_a": "Priya walks across the room toward the whiteboard, her head turned toward it.",
         "motion_b": "She reaches the whiteboard, raises one hand toward it and turns toward the camera."},
        {"id": "scene2_shot1", "title": "S2: The agenda", "kind": "visual", "voice": "narrator",
         "uses": ["a silver laptop, open, screen glowing plain white", "a white ceramic coffee mug, steaming",
                  "a stack of three closed notebooks, navy covers"],
         "start": "A bright modern open office with light oak desks, soft daylight. Close-up from slightly above the desk. A silver "
                  "laptop, open, screen glowing plain white, at the center; a white ceramic coffee mug, steaming, on the left; a "
                  "stack of three closed notebooks, navy covers, on the right.",
         "middle": "Same desk and light. The framing has pushed in a little toward the laptop, steam curling up from the mug.",
         "end": "Same scene. The framing is closer on the laptop, the mug and the notebooks softly out of focus at the edges.",
         "motion_a": "The camera pushes in slowly toward the laptop while steam curls up from the mug.",
         "motion_b": "The camera keeps pushing in until the laptop fills the center and the edges blur."},
    ],
}


def _frames_system(look: str, library: bool = False, seconds: int = h3.DEFAULT_CLIP_SECONDS) -> str:
    if look == "slides":
        return _timed(SLIDES_FRAMES_SYSTEM, seconds)
    return _timed(FRAMES_CORE + "\n" + FRAMES_LOOK[look] + ("\n" + LIBRARY_RULES if library else "") + "\n" + FRAMES_KIND,
                  seconds)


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
    slides = body.look == "slides"
    library = [] if slides else _library_names(body)       # a presenter is added to every slide by the pipeline
    phrases = _asset_phrases(body.sheet, library)
    if not phrases:
        raise HTTPException(422, "the style sheet has no characters or props to draw from")
    ids = [s.id for s in body.shots]
    by_id = {s.id: s for s in body.shots}
    keys = {_norm(k) for k in phrases}
    for s in body.shots:
        if not slides and s.kind == "speaking" and _norm(s.voice) not in keys:
            raise HTTPException(422, f"{s.id} is spoken by {s.voice!r}, who is not a character on the style sheet")
    user = (f"{_brief_block(body)}\n\nStyle (appended to every image later; do not repeat it in the frames):\n{body.style}\n\n"
            f"Style sheet (the only characters, props and backgrounds available):\n{json.dumps(body.sheet, indent=1, ensure_ascii=False)}\n\n"
            "Assets: list in `uses` and write in start with exactly these words (a character by name):\n"
            + "\n".join(f"- {k}" for k in phrases) + "\n\n"
            "Shots to write, in order:\n"
            + json.dumps([{"id": s.id, "title": s.title, "kind": s.kind, "voice": s.voice, "beat": s.beat}
                          for s in body.shots], indent=1, ensure_ascii=False) + "\n\n"
            "Worked example of the expected prompts, written for a different video's sheet. Note how every asset in `uses` "
            "appears in start with the sheet's exact words, and how middle and end only move or transform what start "
            "already contains:\n" + json.dumps(SLIDES_FRAMES_EXAMPLE if slides else FRAMES_EXAMPLE[body.look], indent=1, ensure_ascii=False))

    def check(data: dict) -> dict:
        got = data["shots"]
        problems = _require_ids(got, ids, "shots")
        for g in got:
            if problems:
                break
            start = _norm(g["start"])
            if (not g["uses"] and not slides) or len(g["uses"]) > MAX_ASSETS_PER_SHOT:
                problems.append(f"{g['id']}: `uses` needs 1 to {MAX_ASSETS_PER_SHOT} assets, got {len(g['uses'])}")
            for key in g["uses"]:
                if phrases[key] not in start:
                    problems.append(f"{g['id']}: start must contain \"{phrases[key]}\" exactly as the sheet words it "
                                    f"(every asset in `uses` has to be in the start frame)")
            shot = by_id[g["id"]]
            if slides and not re.search(r"'[^']+'", g["start"]):
                problems.append(f"{g['id']}: start must give the slide's exact text in single quotes")
            if not slides and shot.kind == "speaking" and not any(_norm(k) == _norm(shot.voice) for k in g["uses"]):
                problems.append(f"{g['id']}: the speaker {shot.voice!r} must be in `uses`")
            scene = {k: g[k] for k in ("id", "start", "middle", "end", "motion_a", "motion_b")}
            try:
                h3.validate_scene(scene)
            except ValueError as exc:
                problems.append(str(exc))
            for k in ("middle", "end"):
                if not g[k].lower().startswith("same"):
                    problems.append(f"{g['id']}: '{k}' must begin with 'Same ...' and describe only the change")
            if body.format == "dialogue" and shot.kind == "speaking":
                for k in ("motion_a", "motion_b"):
                    if re.search(r"\bto (the )?camera\b", g[k], re.I):
                        problems.append(f"{g['id']}: {k} says the speaker talks to camera, but this is a dialogue: "
                                        f"they speak to the other character")
        if problems:
            raise ValueError("\n".join(problems))
        lib = {_norm(n): n for n in library}
        return {"scenes": [{**{k: v for k, v in g.items() if k != "uses"},
                            **({"characters": [lib[_norm(k)] for k in g["uses"] if _norm(k) in lib]} if library else {})}
                           for g in got]}

    return _generate(_frames_system(body.look, bool(library), body.clip_seconds), user, "frame_prompts", _frames_schema(list(phrases)), check, attempts=3)


# ------------------------------------------------------------------ 4. lines (dialogue + narration)
LINES_SYSTEM = """You write every spoken line of a short explainer video. Each shot is [[SHOT]] seconds: line one is spoken over the
first [[CLIP]] seconds, line two over the next [[CLIP]] seconds, while the picture shows the matching motion. Every shot says who
speaks (`voice`): "narrator" speaks over the picture; any other name is a character on screen speaking.

Rules for ALL lines:
- Exactly TWO lines per shot. Length depends on who speaks: a NARRATOR line is [[NARR_ASK]] words (about [[NARR_SPOKEN]]
  seconds spoken, which fills its [[CLIP]] second half; NEVER more than [[NARR_MAX]]); a line spoken by a character on screen is
  [[CHAR_ASK]] words (NEVER more than [[CHAR_MAX]]: a longer line is cut off). Count them. Short, spoken, conversational.
- Each line is a complete, true, meaningful thought that makes sense on its own. Read each one as a listener would:
  if it is vague, awkward or says nothing, rewrite it with a real point. Do not pad with filler.
- All the lines together are ONE continuous spoken piece, heard in order like a single person talking without a break.
  Every line picks up the thought of the line before it: build on it, answer it, contrast it, or take its next step,
  using a natural connector where it fits (so, but, now, that is why, here, even then, which means). Line two of a
  shot continues line one; line one of the next shot continues line two of the previous shot, even when the slide or
  topic changes, so the listener hears one train of thought and never a list of separate statements. Never restart
  or re-introduce the topic, never open two lines in a row the same way, never repeat a phrase.
  Shot 1 opens with a hook; the last shot ends with a clear takeaway.
- Before you answer, read every line in order as one speech. A line that could be moved to another place without
  anyone noticing does not connect: rewrite it so it answers the line before it and sets up the line after it.
- No stage directions, no quotation marks, no digits, no lists, no emoji. Write numbers as words.
- Be accurate and stay inside the brief. Write in the requested language.

Narrator shots (voice "narrator"): the narrator is a teacher, not a describer. Each line states an idea, fact or
instruction that the picture illustrates and explains why it matters. Never narrate physical actions ("she bites her
lip"); explain what the image means. Line one fits what is on screen in the first half (motion_a) and line two the
second half (motion_b): the viewer hears about the thing at the moment they see it. No character names.

Speaking shots (voice is a character): the character says the lines in their own natural way of talking, to the
viewer (presenter) or to the other character (dialogue). Do not describe what they are doing, and do
not announce their own gestures. In a dialogue, consecutive speaking shots are one conversation: replies answer what
was just said, people may react, ask, agree or push back, and names are used only the way people really use them.
A speaking line must work when spoken aloud with its gesture, so keep it direct."""

SLIDES_LINES = """

Presentation (look slides): every shot is one slide explained by the presenter, who speaks both lines to the viewer
and teaches the idea; the presenter does not narrate their own work, so no "I show", "I use", "I treat", "I compare"
and not a habit of starting lines with "I". When the slide's key item is an equation or formula, say it aloud in
words, spelled out the way a person reads it ("E equals m c squared"), in the line that appears with it. Line one is said while the first highlight appears on the slide (first_half_shows), line two while the
second does: refer to the highlighted item by its meaning and say numbers in words ("seventy three percent"). Do not
read the whole slide aloud, do not describe the highlight or the presenter's gestures, and add the reason the item
matters rather than repeating its label."""


def _lines_system(look: str, seconds: int = h3.DEFAULT_CLIP_SECONDS) -> str:
    b = _budget(seconds)
    text = (LINES_SYSTEM + (SLIDES_LINES if look == "slides" else "")).replace("[[NARR_ASK]]", b.narr_ask) \
        .replace("[[NARR_MAX]]", str(b.narr_max)).replace("[[NARR_SPOKEN]]", str(b.narr_spoken)) \
        .replace("[[CHAR_ASK]]", b.char_ask).replace("[[CHAR_MAX]]", str(b.char_max))
    return _timed(text, seconds)


LINES_EXAMPLE = {
    "narrator": [
        {"voice": "narrator", "kind": "action", "first": "Phishing starts with a tempting message that looks important.",
         "second": "But a hidden hook is already waiting behind that harmless envelope."},
        {"voice": "narrator", "kind": "visual", "first": "One quick report protects far more than your own inbox.",
         "second": "It strengthens the whole workplace against every future attack."},
    ],
    "presenter": [
        {"voice": "Priya", "kind": "speaking", "first": "Most meetings fail before anyone speaks a word.",
         "second": "So start every meeting by stating its purpose."},
        {"voice": "Priya", "kind": "speaking", "first": "Once everyone knows the goal, discussion stays focused.",
         "second": "Then close by naming who does what, and by when."},
    ],
    "dialogue": [
        {"voice": "Priya", "kind": "speaking", "first": "Before we begin, what decision must this meeting make?",
         "second": "If we cannot name it, we should not meet."},
        {"voice": "Daniel", "kind": "speaking", "first": "Fair point, I assumed we were just sharing updates.",
         "second": "Let me write the decision on the board."},
    ],
}


def _lines_schema() -> dict:
    return _obj(shots=_arr(_obj(id=_STR, first=_STR, second=_STR)))


def _opening_word(line: str) -> str:
    words = re.findall(r"\w+", line.lower())
    return words[0] if words else ""


def _same_openings(shots: list, written: dict[str, tuple[str, str]]) -> list[str]:
    """Lines heard one after another must not open with the same word: a run of "I ..." lines or "Now ..." lines is
    the sound of separate statements, not of one continuous piece. Reads every shot's lines in playing order,
    with the lines being written replacing the old ones and recorded character lines kept."""
    heard = []
    for s in shots:
        a, b = written.get(s.id, (s.line_a.strip(), s.line_b.strip()))
        heard += [(s.id, "first", a), (s.id, "second", b)]
    problems = []
    for (sid0, k0, l0), (sid1, k1, l1) in zip(heard, heard[1:]):
        word = _opening_word(l1)
        if word and word == _opening_word(l0) and sid1 in written:
            problems.append(f"{sid1} {k1} opens with \"{word}\" like the line before it ({sid0} {k0}); "
                            f"open it differently and make it continue that line: \"{l1}\"")
    return problems


@router.post("/lines")
def write_lines(body: LinesIn) -> dict:
    budget = _budget(body.clip_seconds)
    if any(not (s.motion_a.strip() and s.motion_b.strip()) for s in body.shots):
        raise HTTPException(422, "every shot needs its motion text first: generate the frame prompts, or write them")
    speaking = {s.id for s in body.shots if s.kind == "speaking"}
    fixed = speaking if body.narrator_only else set()
    if body.narrator_only and fixed == {s.id for s in body.shots}:
        raise HTTPException(422, "no narrator shots to write: every shot is spoken by a character")
    if any(not (s.line_a.strip() and s.line_b.strip()) for s in body.shots if s.id in fixed):
        raise HTTPException(422, "narrator_only needs each character shot's existing lines")
    ids = [s.id for s in body.shots if s.id not in fixed]
    shots = [{"id": s.id, "title": s.title, "kind": s.kind, "voice": s.voice if s.kind == "speaking" else NARRATOR,
              "idea_to_teach": s.beat, "first_half_shows": s.motion_a, "second_half_shows": s.motion_b,
              **({"already_recorded_do_not_write": [s.line_a.strip(), s.line_b.strip()]} if s.id in fixed else {})}
             for s in body.shots]
    examples = LINES_EXAMPLE["narrator"] + (LINES_EXAMPLE[body.format] if body.format != "narrated" else [])
    user = (f"{_brief_block(body)}\n\nShots, in order:\n{json.dumps(shots, indent=1, ensure_ascii=False)}\n\n"
            + ("Shots marked already_recorded_do_not_write are spoken by characters and cannot change: do not write "
               "them and do not return them; write only the other shots so the narration connects to those lines.\n\n"
               if fixed else "")
            + _length_note(body.language, budget)
            + "Worked example of the voice and length (different videos; never reuse their sentences):\n"
            + json.dumps(examples, indent=1, ensure_ascii=False))

    thai = bool(_length_note(body.language, budget))

    def check(data: dict) -> dict:
        got = data["shots"]
        problems = _require_ids(got, ids, "shots")
        if not problems:
            for g in got:
                for k in ("first", "second"):
                    n = _spoken_words(g[k])
                    low, high, ask = ((budget.char_min, budget.char_max, budget.char_ask) if g["id"] in speaking else
                                      (budget.narr_min, budget.narr_max, budget.narr_ask))
                    if not low <= n <= high:
                        if thai:
                            letters = len(_THAI_LETTER.findall(g[k]))
                            problems.append(f"{g['id']} {k} has {letters} letters, needs {round(low * THAI_CHARS_PER_WORD)}"
                                            f" to {round(high * THAI_CHARS_PER_WORD)}: \"{g[k]}\"")
                        else:
                            problems.append(f"{g['id']} {k} has {n} words, needs {ask}: \"{g[k]}\"")
            problems += _same_openings(body.shots, {g["id"]: (g["first"], g["second"]) for g in got})
        if problems:
            raise ValueError("\n".join(problems))
        return {"scenes": [{"id": g["id"], "line_a": g["first"].strip(), "line_b": g["second"].strip()}
                           for g in got]}

    return _generate(_lines_system(body.look, body.clip_seconds), user, "lines", _lines_schema(), check)


# ------------------------------------------------------------------ sound effects
# One prompt per half-scene for a text-to-sound-effect model (Stable Audio Open, h3.sfx_clips). The same words
# make a different sound in a cartoon than in a photograph, so the Director writes them for the video's look, the
# tone of the brief and what the shot is, rather than one generic "swoosh" for every video.
SFX_MIN_WORDS, SFX_MAX_WORDS = 3, 18
# the model would put these in the sound: speech, singing and music are made separately
SFX_NOT_SOUND = re.compile(r"\b(music\w*|songs?|melod\w*|sing(?:s|ing|ers?)?|lyrics?|voices?|speech|speak\w*|talk\w*|"
                           r"narrat\w*|dialogue|words?|say\w*)\b", re.I)    # not "single": a single click is a sound
# a moment the finished video cannot find in a frame
SFX_VAGUE_MOMENT = re.compile(r"^(the |a )?(whole |entire )?(scene|shot|clip|video|action|animation|half|picture|slide|frame)s?$"
                              r"|\b(something|anything|everything|stuff|things?)\b", re.I)
SFX_MOMENT_WORDS = (2, 12)
# a photographic video must not get cartoon sound design
SFX_CARTOON_ONLY = re.compile(r"\b(cartoon\w*|boing\w*|slide whistle|sparkl\w*|comical|zany|playful)\b", re.I)

SFX_SYSTEM = """You write the sound effects of a short explainer video: one prompt for each half of every shot. A prompt goes
to a text-to-sound-effect model. A half is [[CLIP]] seconds long. The speech, the narration and the music are made
separately, so you write only effects and room sound, never anything spoken or sung.

What a good prompt is:
- [[MIN]] to [[MAX]] words describing only what is heard: the thing that makes the sound, its material or character, and how
  the sound moves in time ("a single soft click, then a low electric hum"; "a slow wooden creak"; "a quick rising whoosh").
  One or two sounds in a half, never a crowded soundscape.
- Describe the sound the thing makes, not the picture. Never write music, a song, a melody, voices, speech, talking,
  words or narration, not even as background: the model would put them in.
- Fit the half. first_half_shows and second_half_shows say what is on screen in each half; the sound lands with that
  action. When nothing on screen would make a sound, or a sound would only get in the way, return an empty string: silence
  is a real choice and often the better one. Do not fill every half, and never fill one just to fill it.
- Two kinds of sound, and every sound is one of them.
  A ONE-OFF goes with something that visibly happens at one instant (a bulb lighting, a coin landing, a door opening).
  Write it as one short, sudden sound of about two seconds, and in "moment" say in a few words what the viewer sees at
  that instant ("the bulb lights up"). The finished video places the sound where that instant happens in the rendered
  clip, so the moment must be something visible in a single frame. Never a vague moment ("the scene", "the action").
  AMBIENCE goes with the whole half (a room hum, rain, a crowd): write a steady sound and leave "moment" empty.
  If you cannot name one visible instant for a sound, make it ambience or leave it silent.

Match the video, in this order.
1. The look decides the whole style of sound.
[[LOOK]]
2. The tone of the brief and audience come next, whatever the look. A serious subject (security, safety, health, money,
   compliance, a warning) gets restrained, low sounds and fewer of them, even in a cartoon look: no comic sounds. A light,
   playful subject can have brighter, bigger ones.
3. Then the kind of each shot.
[[KIND]]

Return one entry per shot, in the same order, with the same ids:
{"shots": [{"id", "first", "first_moment", "second", "second_moment"}]}. "first" is the sound of the first half and
"second" of the second half; "first_moment" and "second_moment" are the visible instants of one-offs, or empty."""

SFX_LOOK_RULES = {
    "illustrated": """   The pictures are flat cartoon illustrations, so the sound is cartoon sound design: light, stylised, a little
   exaggerated and clean (a bubbly pop, a springy boing, a quick slide-whistle swoosh, a glittering sparkle, a soft
   rubbery thud, a squeak). It is not recorded real-world foley: a cartoon door does not creak like a real one. Put the
   word "cartoon" or "playful" in the prompt where it helps the model.""",
    "realistic": """   The pictures are photographs of real people and places, so the sound is natural recorded foley and room sound: real
   materials in real spaces (a wooden door creaking, paper sliding on a desk, keys clicking on a keyboard, a quiet office
   hum). Never cartoon sounds: no boing, pop, sparkle, slide whistle or exaggeration. Name the material and the place
   where it matters ("a heavy wooden door", "a small tiled room").""",
    "slides": """   Every shot is a presentation slide explained by a presenter, so the sounds are subtle interface sounds that mark
   what appears: a soft click, a gentle whoosh as an item slides in, a light tick or pop as a highlight appears, a
   quiet rising tone for a reveal, a soft chime on the key point. Keep them sparse and quiet: the presenter carries the
   shot, the effects only punctuate it. No room tone, no ambience.""",
}

SFX_KIND_RULES = {
    "speaking": """   speaking: a character is talking on screen. Write only a quiet room or environment tone that fits the place, or
   a small physical sound, or an empty string. Nothing that competes with speech and nothing made by the character's
   mouth. The effects are also pushed down while anyone speaks.""",
    "action": """   action: something visibly happens. Give the sound that action makes, landing when it happens.""",
    "visual": """   visual: the topic itself is shown (an object, a place, a process, a screen). Give the sound that thing makes,
   or the quiet character of the place.""",
}
SFX_SLIDES_KIND = """   In a presentation the presenter speaks in every shot, so the shot kinds do not change anything: use the interface
   sounds above."""

SFX_EXAMPLE = {
    "illustrated": [
        {"id": "example1", "first": "a bubbly cartoon pop with a light sparkle", "first_moment": "the star bursts out of the box",
         "second": "a soft playful hum of a busy little town", "second_moment": ""},
        {"id": "example2", "first": "", "first_moment": "", "second": "a springy playful boing",
         "second_moment": "the ball bounces off the shelf"}],
    "realistic": [
        {"id": "example1", "first": "a heavy wooden door creaking open in a quiet hallway",
         "first_moment": "the door swings open", "second": "a quiet office hum with distant keyboard clicks",
         "second_moment": ""},
        {"id": "example2", "first": "", "first_moment": "", "second": "a single glass jar landing on a wooden table",
         "second_moment": "the jar lands on the table"}],
    "slides": [
        {"id": "example1", "first": "a soft click", "first_moment": "the title appears on the slide",
         "second": "a light pop", "second_moment": "the highlight circle appears around the number"},
        {"id": "example2", "first": "", "first_moment": "", "second": "a soft chime", "second_moment": "the key point is revealed"}],
}


class SfxIn(Brief):
    shots: list[Shot] = Field(min_length=1)


def _sfx_system(look: str, kinds: set[str], seconds: int = h3.DEFAULT_CLIP_SECONDS) -> str:
    """The sound-effect instructions for this video: only the look's style and the kinds of shot it has."""
    kind_rules = SFX_SLIDES_KIND if look == "slides" else "\n".join(SFX_KIND_RULES[k] for k in KINDS if k in kinds)
    text = SFX_SYSTEM.replace("[[LOOK]]", SFX_LOOK_RULES[look]).replace("[[KIND]]", kind_rules) \
        .replace("[[MIN]]", str(SFX_MIN_WORDS)).replace("[[MAX]]", str(SFX_MAX_WORDS))
    return _timed(text, seconds)


def _sfx_schema() -> dict:
    return _obj(shots=_arr(_obj(id=_STR, first=_STR, first_moment=_STR, second=_STR, second_moment=_STR)))


def _sfx_problems(look: str, got: list[dict]) -> list[str]:
    problems = []
    for g in got:
        for k in ("first", "second"):
            effect, moment = g[k].strip(), g[f"{k}_moment"].strip()
            if moment and not effect:
                problems.append(f"{g['id']} {k} has a moment (\"{moment}\") but no sound: give the sound or empty the moment")
            if moment:
                words = len(moment.split())
                if not SFX_MOMENT_WORDS[0] <= words <= SFX_MOMENT_WORDS[1] or SFX_VAGUE_MOMENT.match(moment):
                    problems.append(f"{g['id']} {k}_moment \"{moment}\" is not one visible instant of "
                                    f"{SFX_MOMENT_WORDS[0]} to {SFX_MOMENT_WORDS[1]} words (\"the bulb lights up\"): "
                                    f"name the instant, or make the sound ambience with an empty moment")
            if not effect:
                continue
            words = len(effect.split())
            if not SFX_MIN_WORDS <= words <= SFX_MAX_WORDS:
                problems.append(f"{g['id']} {k} has {words} words, needs {SFX_MIN_WORDS} to {SFX_MAX_WORDS} "
                                f"(or an empty string for silence): \"{effect}\"")
            if SFX_NOT_SOUND.search(effect):
                problems.append(f"{g['id']} {k} mentions \"{SFX_NOT_SOUND.search(effect).group(0)}\": speech, singing and "
                                f"music are made separately, so describe only the sound of things: \"{effect}\"")
            if look == "realistic" and SFX_CARTOON_ONLY.search(effect):
                problems.append(f"{g['id']} {k} is a cartoon sound (\"{SFX_CARTOON_ONLY.search(effect).group(0)}\") in a "
                                f"photographic video: use a natural recorded sound: \"{effect}\"")
    if got and not any(g[k].strip() for g in got for k in ("first", "second")):
        problems.append("every half is empty: write an effect wherever something on screen makes a sound")
    return problems


@router.post("/sfx")
def write_sfx(body: SfxIn) -> dict:
    if any(not (s.motion_a.strip() and s.motion_b.strip()) for s in body.shots):
        raise HTTPException(422, "every shot needs its motion text first: generate the frame prompts, or write them")
    ids = [s.id for s in body.shots]
    shots = [{"id": s.id, "title": s.title, "kind": s.kind, "idea": s.beat,
              "first_half_shows": s.motion_a, "second_half_shows": s.motion_b} for s in body.shots]
    user = (f"{_brief_block(body)}\n\nShots, in order:\n{json.dumps(shots, indent=1, ensure_ascii=False)}\n\n"
            "Worked example of the style and length for this look (a different video; never reuse its sounds):\n"
            + json.dumps({"shots": SFX_EXAMPLE[body.look]}, indent=1, ensure_ascii=False))

    def check(data: dict) -> dict:
        got = data["shots"]
        problems = _require_ids(got, ids, "shots") or _sfx_problems(body.look, got)
        if problems:
            raise ValueError("\n".join(problems))
        return {"scenes": [{"id": g["id"], "sfx_a": g["first"].strip(), "sfx_a_moment": g["first_moment"].strip(),
                            "sfx_b": g["second"].strip(), "sfx_b_moment": g["second_moment"].strip()} for g in got]}

    return _generate(_sfx_system(body.look, {s.kind for s in body.shots}, body.clip_seconds), user, "sfx",
                     _sfx_schema(), check)
