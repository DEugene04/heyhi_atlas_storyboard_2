"""
app/frame_slice_source.py — plan the chapters of a frame slice video from a source document.

The user gives a document (PDF, TXT, MD or pasted text), optionally says what to focus on, and has already
chosen how many chapters the video has and how long each is. A GPT model reads the document and returns
exactly that many chapters, each with the facts it teaches. It never stretches the material and never
invents: what does not fit is listed as left out.

    POST /frame-slice/ai/outline   (multipart) file | text, focus, scenes, shots_per_scene, clip_seconds, language, audience
                                   -> brief + chapters (title, covers, points, source) + left_out

Stateless like the other AI stages: the browser keeps the outline (the user can edit it) and sends it to
POST /frame-slice/ai/script, which then writes the shot list around those chapters.

A document that fits one prompt is read whole. A longer one is first condensed section by section (the focus
decides what each digest keeps), and the plan is made from the digests. Numbers in the plan must appear in
the document, which catches invented or miscalculated figures.

415 = not a PDF/TXT/MD, 413 = too big, 422 = unreadable or empty, plus the AI stages' 502 / 503.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app import frame_slice_ai as ai
from bench import h3_three_frame_pipeline as h3

router = APIRouter(prefix="/frame-slice/ai", tags=["Frame slice AI"])

MAX_SOURCE_BYTES = 25 * 1024 * 1024
MIN_SOURCE_CHARS = 200            # below this a PDF has no text layer (a scan)
DIRECT_CHARS = 240_000            # about 60k tokens: read whole up to here
SECTION_CHARS = 30_000            # a longer document is condensed in sections of this size
DIGEST_WORKERS = 4
SPEECH_WORDS_PER_SECOND = 2.0     # what fits: used only to tell the model how little room there is
SOURCE_SUFFIXES = {".pdf", ".txt", ".md"}


# ------------------------------------------------------------------ reading the document
def read_source(name: str, data: bytes) -> list[tuple[str, str]]:
    """The document as (label, text) blocks: a PDF page each, a text file in paragraph groups."""
    suffix = Path(name or "").suffix.lower()
    if suffix not in SOURCE_SUFFIXES:
        raise HTTPException(415, "only .pdf, .txt and .md files are accepted (or paste the text)")
    if suffix == ".pdf":
        import pymupdf
        try:
            doc = pymupdf.open(stream=data, filetype="pdf")
        except Exception as exc:
            raise HTTPException(422, f"this PDF could not be opened: {exc}")
        with doc:
            return [(f"page {i}", p.get_text().strip()) for i, p in enumerate(doc, 1) if p.get_text().strip()]
    try:
        return split_text(data.decode("utf-8-sig"))
    except UnicodeDecodeError:
        raise HTTPException(422, "the file is not UTF-8 text")


def split_text(text: str) -> list[tuple[str, str]]:
    """Paragraphs grouped into blocks of about 3000 characters, labelled 'part N'."""
    blocks, current = [], ""
    for para in re.split(r"\n\s*\n", text.strip()):
        if current and len(current) + len(para) > 3000:
            blocks.append(current)
            current = ""
        current += ("\n\n" if current else "") + para.strip()
    if current:
        blocks.append(current)
    return [(f"part {i}", b) for i, b in enumerate(blocks, 1)]


def _sections(blocks: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Consecutive blocks grouped into sections of up to SECTION_CHARS, labelled by their first and last block."""
    out, group = [], []
    for block in blocks + [None]:
        if block is None or (group and sum(len(t) for _, t in group) + len(block[1]) > SECTION_CHARS):
            if group:
                first, last = group[0][0], group[-1][0]
                out.append((first if first == last else f"{first} to {last}", "\n\n".join(f"[{lbl}]\n{t}" for lbl, t in group)))
            group = []
        if block is not None:
            group.append(block)
    return out


# ------------------------------------------------------------------ numbers must come from the document
_NUMBER = re.compile(r"\d[\d,.]*\d")
_NUMBER_LOOSE = re.compile(r"\d[\d,. ]*\d")      # a PDF often lays 1,200 out as '1 200'


def _digits(token: str) -> str:
    return re.sub(r"\D", "", token)


def _source_numbers(text: str) -> set[str]:
    return {_digits(t) for rx in (_NUMBER, _NUMBER_LOOSE) for t in rx.findall(text)}


# ------------------------------------------------------------------ the model calls
OUTLINE_SYSTEM = """You are the editor who turns a source document into the chapter plan of a short explainer video.
The video has a fixed length, so you choose what the viewer needs most and leave the rest out. You never stretch the
material to fill the room and you never invent.

Rules:
- Return exactly the number of chapters you are given, in the order the viewer should meet them. A chapter is one
  topic. Each of its shots teaches one idea, so a chapter holds about as many points as it has shots, never more
  than twice as many.
- Choose by importance. A document shows what matters through its own emphasis: its summary, headings, conclusions
  and the points it repeats. Drop background, history, examples and detail that the main message does not need.
- When the user gives a focus, build the plan around it: the focus gets the chapters and the room first, and other
  material appears only as the context needed to understand it. Use only what the document says about the focus. If
  the document says nothing about part of the focus, do not make anything up: say so in `left_out`.
- With no focus, cover the document's main message from start to end, giving more room to its larger parts.
- A point is one fact, step or claim in one short sentence. Keep names, terms and numbers exactly as the document
  writes them; never round, convert, add up or estimate a number.
- Order the chapters so the ideas build. The first sets up what this is and why it matters (only if the document
  says why); the last lands the takeaway or next step (only if the document gives one).
- `brief` is two or three sentences saying what the video explains and for whom. `source` says where a chapter's
  facts come from (pages or sections). `left_out` lists, one short line each, the important things that did not fit
  and any part of the focus the document does not cover; it is empty only when nothing was left out.
- Write in English. Keep proper names and quoted terms as they are in the document."""

DIGEST_SYSTEM = """You condense one section of a long document so that a video's chapter plan can be made from digests alone.
Write a digest of at most 350 words: the section's main points as short factual sentences, keeping every important
name, term and number exactly as written (never round, convert or add up numbers). Mention the pages or part labels
the points come from. Prefer what the document stresses (conclusions, summaries, repeated points). When the user gave
a focus, keep everything the section says about it in full and shorten the rest. If the section has nothing worth
keeping, say so in one sentence. Write in English."""


def _outline_schema() -> dict:
    return ai._obj(brief=ai._STR,
                   chapters=ai._arr(ai._obj(title=ai._STR, covers=ai._STR, points=ai._arr(ai._STR), source=ai._STR)),
                   left_out=ai._arr(ai._STR))


def _digest(label: str, text: str, focus: str, spend: ai.Spend) -> str:
    user = (f"Focus: {focus}\n\n" if focus else "") + f"Section ({label}):\n{text}"

    def check(data: dict) -> dict:
        if not data.get("digest", "").strip():
            raise ValueError("the digest is empty")
        return data
    return ai._generate(DIGEST_SYSTEM, user, "digest", ai._obj(digest=ai._STR), check, spend=spend)["digest"].strip()


def plan_outline(blocks: list[tuple[str, str]], *, focus: str, scenes: int, shots_per_scene: int,
                 clip_seconds: int, language: str, audience: str, spend: ai.Spend) -> dict:
    full = "\n\n".join(f"[{lbl}]\n{t}" for lbl, t in blocks)
    seconds = 2 * clip_seconds * shots_per_scene
    condensed = len(full) > DIRECT_CHARS
    if condensed:
        sections = _sections(blocks)
        with ThreadPoolExecutor(max_workers=DIGEST_WORKERS) as pool:
            digests = list(pool.map(lambda s: _digest(s[0], s[1], focus, spend), sections))
        material = ("The document was too long to read at once: these are digests of its sections, in order.\n\n"
                    + "\n\n".join(f"Section ({lbl}):\n{d}" for (lbl, _), d in zip(sections, digests)))
    else:
        material = f"The document:\n\n{full}"
    user = (f"Plan {scenes} chapters of {shots_per_scene} shots each: every chapter is {seconds} seconds "
            f"({shots_per_scene} shots of {2 * clip_seconds} s), the whole video {scenes * seconds} seconds. "
            f"That is room for about {int(scenes * seconds * SPEECH_WORDS_PER_SECOND)} spoken words in total, "
            f"so only the most important points fit.\n"
            f"Spoken language of the finished video: {language or 'English'}\n"
            + (f"Audience: {audience}\n" if audience else "")
            + (f"Focus requested by the user: {focus}\n" if focus else "No focus given: choose what matters most.\n")
            + f"\n{material}")
    known = _source_numbers(full)
    most = 2 * shots_per_scene

    def check(data: dict) -> dict:
        chapters, problems = data.get("chapters", []), []
        if len(chapters) != scenes:
            problems.append(f"need exactly {scenes} chapters, got {len(chapters)}")
        if len(data.get("brief", "").strip()) < 10:
            problems.append("the brief is empty")
        for i, ch in enumerate(chapters, 1):
            if not ch["title"].strip() or not ch["covers"].strip():
                problems.append(f"chapter {i} has an empty title or covers")
            points = [p.strip() for p in ch["points"] if p.strip()]
            if not points:
                problems.append(f"chapter {i} has no points")
            elif len(points) > most:
                problems.append(f"chapter {i} has {len(points)} points but its {shots_per_scene} shots hold at most {most}: keep the most important")
            for p in points:
                problems += [f"chapter {i}: the number {n!r} in {p!r} is not in the document; use the document's own figures"
                             for n in _NUMBER.findall(p) if _digits(n) not in known and len(_digits(n)) > 1]
        if problems:
            raise ValueError("\n".join(problems))
        return {"brief": data["brief"].strip(),
                "chapters": [{"title": c["title"].strip(), "covers": c["covers"].strip(),
                              "points": [p.strip() for p in c["points"] if p.strip()], "source": c["source"].strip()}
                             for c in chapters],
                "left_out": [x.strip() for x in data.get("left_out", []) if x.strip()]}

    out = ai._generate(OUTLINE_SYSTEM, user, "chapter_plan", _outline_schema(), check, attempts=3, spend=spend)
    out["info"] = {"characters": len(full), "sections": len(blocks), "condensed": condensed,
                   "scenes": scenes, "shots_per_scene": shots_per_scene}
    return out


# ------------------------------------------------------------------ the endpoint
@router.post("/outline")
def write_outline(
    file: UploadFile | None = File(None),
    text: Annotated[str, Form()] = "",
    focus: Annotated[str, Form(max_length=1000)] = "",
    scenes: Annotated[int, Form(ge=1, le=8)] = 5,
    shots_per_scene: Annotated[int, Form(ge=1, le=5)] = 3,
    clip_seconds: Annotated[int, Form(ge=h3.MIN_CLIP_SECONDS, le=h3.MAX_CLIP_SECONDS)] = h3.DEFAULT_CLIP_SECONDS,
    language: Annotated[str, Form(max_length=40)] = "English",
    audience: Annotated[str, Form(max_length=300)] = "",
) -> dict:
    if file is not None and file.filename:
        data = file.file.read(MAX_SOURCE_BYTES + 1)
        if len(data) > MAX_SOURCE_BYTES:
            raise HTTPException(413, f"the file is over {MAX_SOURCE_BYTES // (1024 * 1024)} MB")
        blocks = read_source(file.filename, data)
    elif text.strip():
        blocks = split_text(text)
    else:
        raise HTTPException(422, "give a document (PDF, TXT or MD) or paste its text")
    if sum(len(t) for _, t in blocks) < MIN_SOURCE_CHARS:
        raise HTTPException(422, "the document has almost no text (a scanned PDF has none: paste the text instead)")
    spend = ai.Spend("outline")
    out = plan_outline(blocks, focus=focus.strip(), scenes=scenes, shots_per_scene=shots_per_scene,
                       clip_seconds=clip_seconds, language=language.strip(), audience=audience.strip(), spend=spend)
    return spend.attach(out)
