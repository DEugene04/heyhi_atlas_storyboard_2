"""
app/clients/sfx_clip_client.py

Decides the sound effects of a clip by looking at the clip itself, after it has been rendered.

A vision model gets frames sampled from the rendered clip, each labelled with its time, and says what the clip sounds
like: a steady ambience for the place (or nothing), and the one-off sounds of things that visibly happen, each with the
time of the first frame in which it happens. Nothing is guessed from the script, so a sound is only asked for when the
picture shows something that would make it, and its time comes from the same look that chose it.

Only what can be trusted is kept. A one-off with low confidence, an unreadable time, a time outside the clip, or a
description that is speech or music (or a cartoon sound in a photographic video) is dropped with its reason: a sound
at the wrong time, or the wrong sound, is worse than none.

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
MAX_EFFECTS = 3                       # one-offs per clip: a clip that is all sound effects is noise
CONFIDENCES = ("high", "medium", "low")

# the sound model would put speech or music in if the words let it
NOT_SOUND = re.compile(r"\b(music\w*|songs?|melod\w*|sing(?:s|ing|ers?)?|lyrics?|voices?|speech|speak\w*|talk\w*|"
                       r"narrat\w*|words?|vocals?|humming|choir)\b", re.I)
# a photographic video must not get cartoon sound design
CARTOON_ONLY = re.compile(r"\b(cartoon\w*|boing\w*|slide whistle|sparkl\w*|comical|zany|playful)\b", re.I)

SYSTEM = """You are the sound designer of a short explainer video. You are given frames from ONE rendered clip, in time
order, each labelled with its time in seconds. You decide what this clip sounds like by looking at what is on screen.
The speech, the narration and the music are made separately: you only decide effects and room sound.

Return two things.
1. "ambience": one steady sound that belongs to the place the clip shows, heard under the whole clip (a room hum, rain, a
   street, a quiet office), or an empty string when the place has no sound worth adding.
2. "effects": the one-off sounds of things that VISIBLY HAPPEN in these frames, each with "time" (the label of the FIRST
   frame in which it has happened or just begun: the bulb is lit, the coin touches the jar), "sound", "see" (what you see
   in that frame that makes it) and "confidence".

Rules for the effects:
- Only what you can see happen. Never a sound for something that is not on screen, never a sound to fill the clip, and
  never a guessed time. If you cannot tell which frame it first happens in, leave it out.
- "confidence": "high" only when the frames before it clearly show it has not happened yet and the frame itself clearly
  shows it has; "medium" when it is fairly clear; "low" when unsure (low ones are thrown away).
- At most [[MAX_EFFECTS]], and fewer is better: pick the moments a viewer would notice a sound missing. Zero is a good answer.
- "sound": [[MIN]] to [[MAX]] words describing only what is heard: the thing that makes it, its material or character, and
  how it moves in time ("a single soft click"; "a heavy glass jar landing on wood"). A short, sudden sound, about two
  seconds. Never music, a song, voices, speech, talking or narration, not even as background.
- Never put an effect in the same place as another, and never one under the first 0.3 seconds (the picture is still
  settling in) or in the last 0.5 seconds (the sound would be cut off).

What the sound is like, in this order.
1. The look decides the style of every sound.
[[LOOK]]
2. The tone of the video comes next, whatever the look. A serious subject (security, safety, health, money, compliance, a
   warning) gets restrained, low sounds and fewer of them, even in a cartoon look: no comic sounds. A light, playful
   subject can have brighter, bigger ones.
3. Then what the shot is.
[[KIND]]
"""

LOOK_RULES = {
    "illustrated": """   The pictures are flat cartoon illustrations, so the sound is cartoon sound design: light, stylised, a little
   exaggerated and clean (a bubbly pop, a springy boing, a quick slide-whistle swoosh, a glittering sparkle, a soft
   rubbery thud, a squeak). It is not recorded real-world foley: a cartoon door does not creak like a real one. Put the
   word "cartoon" or "playful" in the sound where it helps the model.""",
    "realistic": """   The pictures are photographs of real people and places, so the sound is natural recorded foley and room sound: real
   materials in real spaces (a wooden door creaking, paper sliding on a desk, keys clicking on a keyboard, a quiet office
   hum). Never cartoon sounds: no boing, pop, sparkle, slide whistle or exaggeration. Name the material and the place
   where it matters ("a heavy wooden door", "a small tiled room").""",
    "slides": """   The clip is a presentation slide explained by a presenter, so the sounds are subtle interface sounds that mark
   what appears: a soft click, a gentle whoosh as an item slides in, a light tick or pop as a highlight appears, a
   quiet rising tone for a reveal, a soft chime on the key point. Keep them sparse and quiet: the presenter carries the
   shot, the effects only punctuate it. No ambience: return an empty string for it.""",
}

KIND_RULES = {
    "speaking": """   A character is talking on screen. Ambience only if it is quiet room or environment tone, and only the small
   physical sounds you can see (a chair, a hand on a table). Nothing that competes with speech. The effects are also
   pushed down while anyone speaks.""",
    "action": """   Something visibly happens: give the sounds that action makes, landing when it happens.""",
    "visual": """   The topic itself is shown (an object, a place, a process, a screen): the sound that thing makes, or the quiet
   character of the place.""",
}
SLIDES_KIND = """   In a presentation the presenter speaks in every shot, so the kind of shot does not change anything: use the
   interface sounds above."""

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["ambience", "effects"], "properties": {
    "ambience": {"type": "string"},
    "effects": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["time", "sound", "see", "confidence"],
        "properties": {"time": {"type": "number"}, "sound": {"type": "string"}, "see": {"type": "string"},
                       "confidence": {"type": "string", "enum": list(CONFIDENCES)}}}}}}


class ClipError(RuntimeError):
    pass


def system_prompt(look: str, kind: str) -> str:
    kind_rules = SLIDES_KIND if look == "slides" else KIND_RULES[kind]
    return SYSTEM.replace("[[LOOK]]", LOOK_RULES[look]).replace("[[KIND]]", kind_rules) \
        .replace("[[MIN]]", str(SOUND_MIN_WORDS)).replace("[[MAX]]", str(SOUND_MAX_WORDS)) \
        .replace("[[MAX_EFFECTS]]", str(MAX_EFFECTS))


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


def keep_trusted(answer: dict, look: str, first: float, last: float, seconds: float, min_room: float,
                 min_gap: float) -> dict:
    """What can be trusted of the model's answer: {"ambience": str, "effects": [{at, sound, see}], "dropped": [why]}.
    Effects are kept in time order; one too close to an earlier one is dropped."""
    dropped, effects = [], []
    ambience = (answer.get("ambience") or "").strip()
    if look == "slides" and ambience:
        dropped.append(f"ambience \"{ambience}\": none in a presentation")
        ambience = ""
    if ambience and (why := problem_with_sound(look, ambience)):
        dropped.append(f"ambience \"{ambience}\": {why}")
        ambience = ""
    for item in sorted(answer.get("effects", []), key=lambda e: e["time"]):
        sound, at = item["sound"].strip(), float(item["time"])
        label = f"\"{sound}\" at {at:.2f} s"
        if item["confidence"] == "low":
            dropped.append(f"{label}: low confidence")
        elif not first - 1e-6 <= at <= last + 1e-6:
            dropped.append(f"{label}: no such frame")
        elif at < 0.3:
            dropped.append(f"{label}: too early in the clip")
        elif at > seconds - min_room:
            dropped.append(f"{label}: too close to the end of the clip")
        elif (why := problem_with_sound(look, sound)):
            dropped.append(f"{label}: {why}")
        elif effects and at - effects[-1]["at"] < min_gap:
            dropped.append(f"{label}: too close to the sound before it")
        elif len(effects) >= MAX_EFFECTS:
            dropped.append(f"{label}: more than {MAX_EFFECTS} in one clip")
        else:
            effects.append({"at": round(at, 2), "sound": sound, "see": item["see"].strip()})
    return {"ambience": ambience, "effects": effects, "dropped": dropped}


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

    def watch(self, frames: list[tuple[float, Path]], look: str, kind: str, context: str, seconds: float) -> dict:
        """The model's raw answer for one clip: {"ambience": str, "effects": [{time, sound, see, confidence}]}."""
        import openai
        from openai import OpenAI
        content = [{"type": "text", "text": f"{context}\nThe clip is {seconds:g} seconds long. Frames:"}]
        for at, path in frames:
            content.append({"type": "text", "text": f"time {at:.2f} s:"})
            data = base64.b64encode(Path(path).read_bytes()).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}", "detail": "low"}})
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
