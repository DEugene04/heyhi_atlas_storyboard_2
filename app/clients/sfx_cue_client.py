"""
app/clients/sfx_cue_client.py

When does a visible moment happen in a rendered clip? ("the bulb lights up", "the coin lands in the jar".)

Sampled frames of the clip, each labelled with its time, go to a vision model that names the first frame in which the
moment has happened, or says it cannot tell. The pipeline (h3_three_frame_pipeline.find_sfx_time) asks twice, at frames
half a frame apart, and only believes an answer when both agree: a sound effect at the wrong time is worse than none.

The key and model follow the AI authoring stages (HEYHI_OPENAI_API_KEY / OPENAI_API_KEY; ATLAS_SFX_CUE_MODEL, else
ATLAS_FRAME_SLICE_LLM, else gpt-5.5).
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path

from app.paths import REPO_ROOT

CUE_SYSTEM = """You find when something happens in a short video clip. You are given frames from the clip in time order,
each labelled with its time in seconds, and a MOMENT to find. Say the time of the FIRST frame in which the moment has
happened or has just begun: the bulb is lit, the coin touches the jar, the door is open. Use the label of that frame.

Be strict. If the moment never visibly happens in these frames, or you cannot tell which frame it first happens in,
answer found=false. Never guess a time to be helpful: a wrong time is worse than none.
Set confidence to "high" only when the frames before it clearly show the moment has not happened and the frame itself
clearly shows it has; "medium" when it is fairly clear; "low" when you are unsure."""

CUE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["found", "time", "confidence", "note"],
              "properties": {"found": {"type": "boolean"}, "time": {"type": "number"},
                             "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                             "note": {"type": "string"}}}


class CueError(RuntimeError):
    pass


class OpenAISfxCueClient:
    def __init__(self, model: str | None = None):
        try:
            from dotenv import load_dotenv
            load_dotenv(REPO_ROOT / ".env")                    # never overrides the real environment
        except ImportError:
            pass
        self.key = os.getenv("HEYHI_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not self.key:
            raise CueError("no OpenAI API key on this machine (HEYHI_OPENAI_API_KEY): needed to find when each moment happens")
        self.model = model or os.environ.get("ATLAS_SFX_CUE_MODEL") or os.environ.get("ATLAS_FRAME_SLICE_LLM", "gpt-5.5")
        self.reasoning = os.environ.get("ATLAS_FRAME_SLICE_REASONING", "medium")

    def find_moment(self, frames: list[tuple[float, Path]], moment: str, sound: str,
                    seconds: float) -> tuple[float | None, str, str]:
        """(time of the first frame showing the moment or None, confidence, the model's note)."""
        import openai
        from openai import OpenAI
        content = [{"type": "text", "text": f"MOMENT: {moment}\n(The sound that goes with it: {sound}.)\n"
                                            f"The clip is {seconds:g} seconds long. Frames:"}]
        for at, path in frames:
            content.append({"type": "text", "text": f"time {at:.2f} s:"})
            data = base64.b64encode(Path(path).read_bytes()).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}", "detail": "low"}})
        extra = {"reasoning_effort": self.reasoning} if self.reasoning else {}
        try:
            resp = OpenAI(api_key=self.key, timeout=300).chat.completions.create(
                model=self.model, **extra,
                messages=[{"role": "system", "content": CUE_SYSTEM}, {"role": "user", "content": content}],
                response_format={"type": "json_schema", "json_schema": {"name": "moment", "strict": True, "schema": CUE_SCHEMA}})
        except openai.OpenAIError as exc:
            raise CueError(f"OpenAI request failed: {exc}") from exc
        try:
            answer = json.loads(resp.choices[0].message.content or "")
        except ValueError as exc:
            raise CueError("the vision model did not answer with JSON") from exc
        times = [at for at, _ in frames]
        if not answer["found"] or not times or not min(times) - 1e-6 <= answer["time"] <= max(times) + 1e-6:
            return None, answer["confidence"], answer["note"] or "the moment was not seen"
        return float(answer["time"]), answer["confidence"], answer["note"]
