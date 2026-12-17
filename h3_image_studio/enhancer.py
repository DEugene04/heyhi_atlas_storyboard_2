"""Prompt enhancer logic: which template a mode uses and how the model's answer is read.

Pure functions, no I/O besides reading the template files, so they are testable without ComfyUI. The templates are
the official MiniMax-H3-Image ones as packaged by SatoDive (see prompts/NOTICE.md); the rules follow his engine.py.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

PROMPTS = Path(__file__).parent / "prompts"

TEXT_TO_IMAGE = "text_to_image"
EDIT = "edit"
SWAP = "swap"
MODES = [TEXT_TO_IMAGE, EDIT, SWAP]

DETAILED = "detailed"                 # text to image only: opening paragraph + [Sections]
OFFICIAL = "official"                 # the official MiniMax template (JSON answer)
STYLES = [DETAILED, OFFICIAL]

MIN_PICTURES = {TEXT_TO_IMAGE: 0, EDIT: 1, SWAP: 2}


def _read(name: str) -> str:
    return (PROMPTS / name).read_text(encoding="utf-8")


def _detailed(mode: str, style: str) -> bool:
    return mode == TEXT_TO_IMAGE and style == DETAILED


def task_template(mode: str, style: str) -> str:
    """The task prompt of a mode, with the tag rules filled in at its {tag_rules} marker: every character, object and
    background is defined once as <Subject N> / <Object N> / <Background N> and afterwards referred to only by its tag.
    Text to image gets the generation rules (tag_rules.txt), edit gets the matching addendum to its own <Subject N>
    convention (edit_tag_kinds.txt). Swap is the LoRA's short training format and has no tags."""
    if mode == SWAP:
        return _read("swap_task.txt")
    if _detailed(mode, style):
        template, rules = _read("t2i_detailed_task.txt"), "tag_rules.txt"
    elif mode == TEXT_TO_IMAGE:
        template, rules = _read("t2i_task.txt"), "tag_rules.txt"
    else:
        template, rules = _read("edit_task.txt"), "edit_tag_kinds.txt"
    return template.replace("{tag_rules}", _read(rules).strip())


def system_prompt(mode: str, style: str) -> str:
    if mode == SWAP:
        return _read("swap_system_prompt.txt")
    return _read("detailed_system_prompt.txt" if _detailed(mode, style) else "system_prompt.txt")


def fill_template(template: str, user_prompt: str) -> str:
    """'{input text}' -> the user's prompt; a template without the marker gets it appended."""
    if "{input text}" in template:
        return template.replace("{input text}", user_prompt)
    return template.rstrip() + "\n\nUser input: " + user_prompt + "\noutput_text:"


def named_pictures(prompt: str) -> int:
    """Highest <Picture N> the prompt names (0 when none)."""
    return max([int(n) for n in re.findall(r"<\s*Picture\s+(\d+)\s*>", prompt or "", flags=re.I)] or [0])


def pictures_to_use(mode: str, prompt: str, uploaded: int) -> int:
    """How many of the uploaded pictures reach the model: the mode's minimum (text 0, edit 1, swap 2) or the highest
    <Picture N> the prompt names, whichever is larger. Extra pictures nobody refers to are ignored."""
    return min(uploaded, max(MIN_PICTURES[mode], named_pictures(prompt)))


def split_thinking(text: str) -> tuple[str, str]:
    reasoning, sep, answer = text.partition("</think>")
    if not sep:
        return "", text.strip()
    return reasoning.replace("<think>", "", 1).strip(), answer.strip()


def parse_json_answer(text: str) -> tuple[str, str]:
    """(expanded_caption, aspect ratio) from the first JSON object that has a caption, also inside ``` fences."""
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text or ""):
        try:
            data, _ = decoder.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and data.get("expanded_caption"):
            ratio = data.get("aspect_ratio") or data.get("target_aspect_ratio") or ""
            return str(data["expanded_caption"]).strip(), str(ratio).strip()
    return "", ""


_RATIO_LINE = re.compile(r"^\s*\**\s*aspect[ _-]?ratio\s*\**\s*[:=]\s*\**\s*(\d+(?:\.\d+)?\s*[:x/]\s*\d+(?:\.\d+)?)\s*\**\s*$",
                         re.I | re.M)


def parse_plain_answer(text: str) -> tuple[str, str]:
    """Plain-text answer (detailed writer, swap writer): the prompt and the last 'ASPECT_RATIO: W:H' line, if any."""
    t = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", (text or "").strip()).strip()
    ratio, last = "", None
    for last in _RATIO_LINE.finditer(t):
        pass
    if last:
        ratio = re.sub(r"\s+", "", last.group(1)).replace("x", ":").replace("/", ":")
        t = (t[:last.start()] + t[last.end():]).strip()
    t = re.sub(r"^(final prompt|prompt|output)\s*:\s*", "", t, flags=re.I).strip()
    return (t, ratio) if len(t.split()) >= 8 else ("", "")


def read_answer(raw: str, mode: str, style: str) -> tuple[str, str]:
    """(enhanced prompt, aspect ratio) from the LLM's raw output; ('', '') when nothing usable was written."""
    _, answer = split_thinking(raw)
    caption, ratio = parse_json_answer(answer)
    if not caption:
        caption, ratio = parse_json_answer(raw)
    if not caption and _detailed(mode, style):
        caption, ratio = parse_plain_answer(answer)
    if not caption and mode == SWAP:                      # one short instruction paragraph
        caption, _ = parse_plain_answer(answer)
        caption, ratio = (" ".join(caption.replace('"', " ").split()) if caption else ""), ""
    return caption, ratio
