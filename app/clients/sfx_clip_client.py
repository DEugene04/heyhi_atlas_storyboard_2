"""
app/clients/sfx_clip_client.py

Decides the sound effects of a clip by looking at the clip itself, after it has been rendered.

The WHEN is measured, not guessed: app/clients/sfx_motion.py finds every movement in the clip by comparing frames and
gives each a start time, a length and the area it covers. A vision model is then shown each movement up close (the
changed area before, during and after it, and the whole picture) plus three whole frames of the clip, and answers two
things: what the place sounds like (an ambience, or nothing), and for each movement what it IS and what that movement
would sound like, or no sound when it is not something a viewer expects to hear (a presenter's gestures, a camera
drift). The model never gives a time: a sound is placed at the start of the movement it belongs to, and is as long as
that movement.

Only what can be trusted is kept. A sound with low confidence, a movement the model said makes no sound, a description
that is speech or music (or a cartoon sound in a photographic video) is dropped with its reason: a sound that does not
fit is worse than none.

The key and model follow the AI authoring stages (HEYHI_OPENAI_API_KEY / OPENAI_API_KEY; ATLAS_SFX_CLIP_MODEL, else
ATLAS_FRAME_SLICE_LLM, else gpt-5.5).
"""
from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path

from app.paths import REPO_ROOT

SOUND_MIN_WORDS, SOUND_MAX_WORDS = 3, 18
MAX_EFFECTS = 6                       # one-offs per clip (a slide can animate several things in turn)
EARLIEST_AT = 0.3                     # a sound never starts before this (a movement that starts sooner is placed here)
EFFECT_TAIL = 0.25                    # seconds a sound rings on after its movement ends
SOUND_SHORTEST, SOUND_LONGEST = 0.4, 2.0   # the shortest worth hearing; the longest the sound model is asked for
CONFIDENCES = ("high", "medium", "low")

# the sound model would put speech or music in if the words let it
NOT_SOUND = re.compile(r"\b(music\w*|songs?|melod\w*|sing(?:s|ing|ers?)?|lyrics?|voices?|speech|speak\w*|talk\w*|"
                       r"narrat\w*|words?|vocals?|humming|choir)\b", re.I)
# a photographic video must not get cartoon sound design
CARTOON_ONLY = re.compile(r"\b(cartoon\w*|boing\w*|slide whistle|sparkl\w*|comical|zany|playful)\b", re.I)

SYSTEM = """You are the sound designer of a short explainer video. You are given ONE rendered clip as: three whole
frames (for the place), then a numbered list of MOVEMENTS that software measured in it. Each movement has when it starts,
how long it lasts, how much of the picture changes, and frames of the area that changed (before it, during it, after
it) and the whole picture during it. The timing is measured and is final: you never give a time. The speech, the
narration and the music are made separately: you only decide room sound and the sound of movements.

Return two things.
1. "ambience": one steady sound that belongs to the place the clip shows, heard under the whole clip, or an empty string
   when the place has no sound worth adding.
2. "movements": one answer for EVERY movement in the list, each with:
   - "movement": its number.
   - "see": what actually moves, in plain words: what the thing is, its size and what it is made of, which way it moves
     and how fast. Say it before you decide the sound. If it is a person talking or gesturing, say so.
   - "sound": what that movement would sound like, or an empty string when it should have no sound.
   - "confidence": "high" when you can tell what moves and the sound clearly fits it; "medium" when fairly sure; "low"
     when unsure (low ones are thrown away).

Deciding the sound of a movement.
- No sound (empty string) for what a viewer does not expect to hear: a person or character talking, a mouth, a head, a
  hand or body gesture, a blink, a camera drift, a light or colour shimmer, or a change you cannot make out. Never
  invent a sound to fill the clip. A clip where no movement deserves a sound is a good answer.
- Otherwise the sound is what THAT movement would sound like, with the same shape in time. Work it out from the thing
  itself: its size sets how heavy and low or light and high the sound is; its speed sets how sudden or smooth it is; its
  material sets the texture; its length sets how long the sound lasts; the direction it travels sets how the sound
  moves. Something growing slowly swells for as long as it grows; something dropped lands once and decays; something
  sliding sweeps across; something drawn is a trace that follows the line.
- Describe it in [[MIN]] to [[MAX]] words: the thing, its character, and its shape in time, only what is heard. Never
  music, a song, voices, speech, talking or narration, not even as background.
- Movements that differ get sounds that differ. Never give the same sound to two movements unless they are the same
  kind of motion. Do not fall back on a generic click or whoosh: a click is right only for something small and hard
  snapping into place.

What the sound is like, in this order.
1. The look decides the style of every sound.
[[LOOK]]
2. The tone of the video comes next, whatever the look. A serious subject (security, safety, health, money, compliance, a
   warning) gets restrained, low sounds, even in a cartoon look: no comic sounds. A light, playful subject can have
   brighter, bigger ones.
3. Then what the shot is.
[[KIND]]
"""

LOOK_RULES = {
    "illustrated": """   The pictures are flat cartoon illustrations, so the sound is cartoon sound design: light, stylised, a little
   exaggerated and clean. It is not recorded real-world foley: a cartoon door does not creak like a real one. Put the
   word "cartoon" or "playful" in the sound where it helps the model.""",
    "realistic": """   The pictures are photographs of real people and places, so the sound is natural recorded foley: real materials in
   real spaces. Never cartoon sounds: no boing, pop, sparkle, slide whistle or exaggeration. Name the material and the
   place where it matters ("a heavy wooden door", "a small tiled room").""",
    "slides": """   The clip is a presentation slide explained by a presenter. Sound what actually happens on the slide: a panel sliding
   in, a bar or number growing, an object moving or tipping, paper or tape shifting, an icon appearing. Design a clean
   sound for each from what the element is made of and how it moves; these are for reasoning, not to copy.
   A highlight, circle, underline or arrow that draws itself is the presenter's pointer, so its sound stays small: quiet,
   short and dry, never the main thing in the shot. Make it fit THAT stroke, so strokes sound different from each other:
   a circle is one looping sweep, an underline or the shaft of an arrow one straight pass, a highlight band a broad soft
   swipe that fills in. The tip decides the texture (a thin felt-tip is light and fine, a broad highlighter is soft and
   wide), and the sound is as long as the stroke takes to draw. Only sound the stroke that is being drawn: the old mark
   fading out gets nothing. No scribbling, no repeated scratching, no ambience: return an empty string for it.
   The presenter's bubble never gets a sound. Keep everything on the slide clean and not loud.""",
}

KIND_RULES = {
    "speaking": """   A character is talking on screen. Ambience only if it is quiet room or environment tone, and only the small
   physical sounds you can see (a chair, a hand on a table). Nothing that competes with speech. The effects are also
   pushed down while anyone speaks.""",
    "action": """   Something visibly happens: give the sounds that action makes, landing when it happens.""",
    "visual": """   The topic itself is shown (an object, a place, a process, a screen): the sound that thing makes, or the quiet
   character of the place.""",
}
SLIDES_KIND = """   In a presentation the presenter speaks in every shot, so the kind of shot does not change anything: the
   movements to sound are the ones on the slide, never the presenter."""

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["ambience", "movements"], "properties": {
    "ambience": {"type": "string"},
    "movements": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["movement", "see", "sound", "confidence"],
        "properties": {"movement": {"type": "integer"}, "see": {"type": "string"}, "sound": {"type": "string"},
                       "confidence": {"type": "string", "enum": list(CONFIDENCES)}}}}}}


class ClipError(RuntimeError):
    pass


def system_prompt(look: str, kind: str) -> str:
    kind_rules = SLIDES_KIND if look == "slides" else KIND_RULES[kind]
    return SYSTEM.replace("[[LOOK]]", LOOK_RULES[look]).replace("[[KIND]]", kind_rules) \
        .replace("[[MIN]]", str(SOUND_MIN_WORDS)).replace("[[MAX]]", str(SOUND_MAX_WORDS))


def problem_with_sound(look: str, sound: str) -> str | None:
    """Why a sound description cannot be used, or None."""
    words = len(sound.split())
    if not SOUND_MIN_WORDS <= words <= SOUND_MAX_WORDS:
        return f"{words} words, needs {SOUND_MIN_WORDS} to {SOUND_MAX_WORDS}"
    if NOT_SOUND.search(sound):
        return f"mentions \"{NOT_SOUND.search(sound).group(0)}\": speech and music are made separately"
    if look == "realistic" and CARTOON_ONLY.search(sound):
        return f"a cartoon sound (\"{CARTOON_ONLY.search(sound).group(0)}\") in a photographic video"
    return None


def sound_length(event: dict) -> float:
    """How long the sound of a movement lasts: the movement and a short tail, never shorter than a blip or longer than
    the sound model makes (SOUND_LONGEST)."""
    return round(min(max(event["end"] - event["start"] + EFFECT_TAIL, SOUND_SHORTEST), SOUND_LONGEST), 2)


def keep_trusted(answer: dict, look: str, events: list[dict], seconds: float, min_room: float, min_gap: float) -> dict:
    """What can be trusted of the model's answer: {"ambience": str, "effects": [{at, sound, see, length}], "dropped": [why]}.
    Each effect is at the START of the measured movement it answers (never a time of the model's own; a movement that
    starts before EARLIEST_AT is placed at EARLIEST_AT), in time order;
    one too close to an earlier one is dropped."""
    dropped, effects = [], []
    ambience = (answer.get("ambience") or "").strip()
    if look == "slides" and ambience:
        dropped.append(f"ambience \"{ambience}\": none in a presentation")
        ambience = ""
    if ambience and (why := problem_with_sound(look, ambience)):
        dropped.append(f"ambience \"{ambience}\": {why}")
        ambience = ""
    answered = {}
    for item in answer.get("movements", []):
        answered.setdefault(item["movement"], item)
    for number, event in enumerate(events, start=1):
        item, at = answered.get(number), max(event["start"], EARLIEST_AT)
        sound = (item["sound"] if item else "").strip()
        seen = (item["see"] if item else "").strip()
        label = f"movement {number} at {event['start']:.2f} s ({seen or 'not answered'})"
        if not item:
            dropped.append(f"{label}: the model did not answer it")
        elif not sound:
            dropped.append(f"{label}: no sound for it")
        elif item["confidence"] == "low":
            dropped.append(f"{label}: low confidence in \"{sound}\"")
        elif at > seconds - min_room:
            dropped.append(f"{label}: too close to the end of the clip")
        elif (why := problem_with_sound(look, sound)):
            dropped.append(f"{label}: \"{sound}\" {why}")
        elif effects and at - effects[-1]["at"] < min_gap:
            dropped.append(f"{label}: too close to the sound before it")
        elif len(effects) >= MAX_EFFECTS:
            dropped.append(f"{label}: more than {MAX_EFFECTS} in one clip")
        else:
            effects.append({"at": round(at, 2), "sound": sound, "see": seen, "length": sound_length(event)})
    return {"ambience": ambience, "effects": effects, "dropped": dropped}


def _png(path: Path) -> dict:
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}", "detail": "low"}}


def describe(event: dict, number: int) -> str:
    share = event["strength"] * 100
    size = "a tiny part" if share < 1 else "a small part" if share < 5 else "a large part" if share < 20 else "most"
    x0, y0, x1, y1 = event["box"]
    return (f"Movement {number}: starts at {event['start']:.2f} s, lasts {event['end'] - event['start']:.2f} s, changes "
            f"{size} of the picture (up to {share:.1f} %), in the area from {x0:.0%} to {x1:.0%} across and {y0:.0%} to "
            f"{y1:.0%} down. Frames:")


class OpenAISfxClipClient:
    def __init__(self, model: str | None = None):
        try:
            from dotenv import load_dotenv
            load_dotenv(REPO_ROOT / ".env")                    # never overrides the real environment
        except ImportError:
            pass
        self.key = os.getenv("HEYHI_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not self.key:
            raise ClipError("no OpenAI API key on this machine (HEYHI_OPENAI_API_KEY): needed to watch each clip and "
                            "decide its sound effects")
        self.model = model or os.environ.get("ATLAS_SFX_CLIP_MODEL") or os.environ.get("ATLAS_FRAME_SLICE_LLM", "gpt-5.5")
        self.reasoning = os.environ.get("ATLAS_FRAME_SLICE_REASONING", "medium")

    def watch(self, overview: list[tuple[float, Path]], events: list[dict], look: str, kind: str, context: str,
              seconds: float) -> dict:
        """The model's raw answer for one clip: {"ambience": str, "movements": [{movement, see, sound, confidence}]}.
        `events` are the measured movements, each with its "frames": [(label, png)] (sfx_motion.event_frames)."""
        import openai
        from openai import OpenAI
        content = [{"type": "text", "text": f"{context}\nThe clip is {seconds:g} seconds long. Whole frames of the clip:"}]
        for at, path in overview:
            content += [{"type": "text", "text": f"time {at:.2f} s:"}, _png(path)]
        if not events:
            content.append({"type": "text", "text": "No movement was measured in this clip: answer with an empty list of movements."})
        for number, event in enumerate(events, start=1):
            content.append({"type": "text", "text": describe(event, number)})
            for label, path in event["frames"]:
                content += [{"type": "text", "text": f"{label}:"}, _png(path)]
        extra = {"reasoning_effort": self.reasoning} if self.reasoning else {}
        try:
            resp = OpenAI(api_key=self.key, timeout=300).chat.completions.create(
                model=self.model, **extra,
                messages=[{"role": "system", "content": system_prompt(look, kind)}, {"role": "user", "content": content}],
                response_format={"type": "json_schema", "json_schema": {"name": "clip_sound", "strict": True, "schema": SCHEMA}})
        except openai.OpenAIError as exc:
            raise ClipError(f"OpenAI request failed: {exc}") from exc
        try:
            return json.loads(resp.choices[0].message.content or "")
        except ValueError as exc:
            raise ClipError("the vision model did not answer with JSON") from exc
