# Frame slice pipeline

How a short brief or a source document becomes a narrated video made of storyboard
frames animated by MiniMax H3, which file does what, and how to run each stage from the
web UI or the command line.

---

## 1. What it does

A user describes a video in a few sentences, or uploads a document and says what to
focus on. GPT writes the storyboard: a cast, a list of **shots**, and for each shot
three frames (start, middle, end), two motions and two spoken lines. The user reviews
and edits all of it. Then the system:

1. draws the frames (OpenAI `gpt-image-2`, optionally MiniMax H3-Image for some),
2. renders **two clips per shot** on the company GPU (MiniMax H3, first-frame to
   last-frame), where the middle frame is the shared boundary,
3. gives every line a voice (ElevenLabs), and optionally adds sound effects
   (Stable Audio Open) and music,
4. cuts everything together with ffmpeg into `final/video.mp4` with subtitles.

The only images passed to MiniMax are the two boundary frames of each half; the prompt
describes the motion between them. H3 does **not** take three keyframes in one request,
which is why each shot is two renders. Image and video generation can still change
details or introduce artifacts, so review the rendered clips as well as the keyframes.

It is **human-gated**: every paid step (OpenAI, GPU, ElevenLabs) is a button, and the
backend runs a free **preview** unless the request has `execute: true` (CLI: `--execute`).

It is separate from the Studio (Default) pipeline and from PDF review
([pdf-review-pipeline.md](pdf-review-pipeline.md)), but reuses their ElevenLabs client,
ffmpeg helpers, subtitle renderer and cost log.

### Vocabulary

| Term                                 | Meaning                                                                                                                                            |
| ------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Shot** (a "scene" in the manifest) | The unit the user edits. Two clips long. Has `id`, `kind`, `voice`, three frames, `motion_a`/`motion_b`, `line_a`/`line_b`                         |
| **Half** (`a`, `b`)                  | One clip. `a` runs start→middle, `b` runs middle→end. A `pair` shot has only half `a` (start→end)                                                  |
| **Chapter**                          | A group of shots about one topic. Only exists while planning; the manifest is a flat shot list                                                     |
| **Clip length**                      | `clip_seconds`, one value for the whole project, whole seconds 4 to 10, default 5. Render, line budgets, narration and the final cut all follow it |
| **Look**                             | `illustrated`, `realistic` or `slides`. Switches the prompt vocabulary, never the rules                                                            |
| **Format**                           | `narrated`, `presenter` or `dialogue`. Decides which shots are `speaking`                                                                          |
| **Kind**                             | `speaking` (a character on screen says the line), `action` (something visibly happens, narrator speaks), `visual` (the topic itself shown)         |
| **Sheet**                            | An optional reference page (palette, characters, props, backgrounds) that keeps every shot's look the same                                         |

## 2. Where the code is

| File                                                                                                                                                                                                                                                                 | Role                                                                                                                                                                                                                               |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [bench/h3_three_frame_pipeline.py](../bench/h3_three_frame_pipeline.py)                                                                                                                                                                                              | **The workflow itself** (~1500 lines): manifest loader and validation, all prompts, and the stages `validate`, `sheet`, `frames`, `review`, `render`, `voice`, `narrate`, `sfx`, `assemble`. Runs standalone from the command line |
| [bench/run_h3_bf16.py](../bench/run_h3_bf16.py)                                                                                                                                                                                                                      | MiniMax `sd-cli` wrapper, used only by the local (no server) render route                                                                                                                                                          |
| [bench/examples/](../bench/examples/)                                                                                                                                                                                                                                | Example storyboards: `h3_three_frame_example.json` (two scenes), `h3_sheet_example.json`, `h3_vox_example.json`, `h3_vox_phishing_example.json`                                                                                    |
| [app/frame_slice.py](../app/frame_slice.py)                                                                                                                                                                                                                          | FastAPI router, prefix `/frame-slice`: stores one directory per project, runs the script's stages **as subprocesses**, reports what is on disk, serves files and the UI                                                            |
| [app/frame_slice_ai.py](../app/frame_slice_ai.py)                                                                                                                                                                                                                    | "Write the storyboard for me", prefix `/frame-slice/ai`: `script`, `style`, `frames`, `lines`. Stateless                                                                                                                           |
| [app/frame_slice_source.py](../app/frame_slice_source.py)                                                                                                                                                                                                            | `POST /frame-slice/ai/outline`: reads a PDF/TXT/MD and plans the chapters                                                                                                                                                          |
| [web/frame_slice/](../web/frame_slice/)                                                                                                                                                                                                                              | UI: `index.html`, `app.js`, `styles.css`. Vanilla JS, no build step                                                                                                                                                                |
| [app/clients/video_minimax_h3_client.py](../app/clients/video_minimax_h3_client.py)                                                                                                                                                                                  | HTTP client for the FL2VA `sd-server` on the GPU box                                                                                                                                                                               |
| [app/clients/sts_elevenlabs_client.py](../app/clients/sts_elevenlabs_client.py)                                                                                                                                                                                      | ElevenLabs speech-to-speech (character voices) and text-to-speech (narrator)                                                                                                                                                       |
| [app/clients/sfx_motion.py](../app/clients/sfx_motion.py), [sfx_clip_client.py](../app/clients/sfx_clip_client.py), [sfx_stable_audio_client.py](../app/clients/sfx_stable_audio_client.py), [sfx_stable_audio_worker.py](../app/clients/sfx_stable_audio_worker.py) | Sound effects: measure movement, ask a vision model, generate the sound in a worker process                                                                                                                                        |
| [h3_image_studio/](../h3_image_studio/)                                                                                                                                                                                                                              | MiniMax H3-Image through ComfyUI. Used by the `gpt_minimax` frame engine; also a standalone page                                                                                                                                   |
| [app/pipeline/renderer.py](../app/pipeline/renderer.py)                                                                                                                                                                                                              | Subtitle burning, shared with Studio and PDF review                                                                                                                                                                                |
| [app/costs.py](../app/costs.py)                                                                                                                                                                                                                                      | Cost log (`cost_log.jsonl`)                                                                                                                                                                                                        |
| `tests/test_frame_slice*.py`, `tests/test_frame_engines.py`                                                                                                                                                                                                          | About 215 tests; external services are replaced by fakes (§13)                                                                                                                                                                     |

Mounted in [main.py](../main.py): three routers (`frame_slice`, `frame_slice_ai`,
`frame_slice_source`). The UI is at `GET /frame-slice/`.

**Design rule:** the script is the single source of truth. The API never reimplements
a stage; it validates input, calls `python bench/h3_three_frame_pipeline.py <stage>`
in a subprocess, and reads the results back from disk. That is why the same project
can be run from the UI or from a terminal.

**What to commit** when you branch: the script, its example storyboards, `bench/run_h3_bf16.py`
and this guide. Generated PNG, WebM, HTML and MP4 files go to `_storage/h3_three_frame_runs/<project>/`,
which `.gitignore` excludes. Never commit `.env` or API keys.

## 3. The flow

```
 brief ─┐
        ├─▶ script ─▶ style + sheet ─▶ frame prompts ─▶ lines      (AI authoring, stateless)
 doc ─▶ outline ─┘                                                   │
                                                          user reviews, saves project
                                                                     ▼
 sheet ─▶ frames ─▶ review ─▶ render ─▶ voice / narrate ─▶ sfx ─▶ assemble ─▶ final/video.mp4
 (OpenAI) (OpenAI  (you)    (H3 GPU)   (ElevenLabs)    (vision +   (ffmpeg)
          or H3-                                        Stable
          Image)                                        Audio)
```

### 3.1 Authoring (all stateless, `/frame-slice/ai/...`)

The browser sends the draft it has and merges the answer into it. Nothing is saved
until the user saves the project. You can skip this and write the manifest by hand (§4).

| Endpoint                    | Input                                                                               | Output                                                                                               |
| --------------------------- | ----------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `POST /outline` (multipart) | PDF/TXT/MD file or pasted `text`, `focus`, chapters, shots per chapter, clip length | `brief`, `chapters` (title, covers, points, source), `left_out`. Optional                            |
| `POST /script`              | brief, look, format, library cast, chapters x shots, optional outline               | cast (max 3) and shots: `id`, `title`, `beat`, `kind`, `voice`                                       |
| `POST /style`               | brief + script                                                                      | `style` text and the `sheet`                                                                         |
| `POST /frames`              | + style + sheet                                                                     | `start` / `middle` / `end` / `motion_a` / `motion_b` per shot                                        |
| `POST /lines`               | + frame prompts                                                                     | `line_a` / `line_b` per shot. `narrator_only` rewrites only narrator lines and keeps character lines |

How they stay reliable ([frame_slice_ai.py](../app/frame_slice_ai.py), `_generate`):
schema-constrained JSON (`strict` json_schema), then a **check function** that lists
every problem, then one retry that quotes the problems back to the model. After that
the call fails with 502. The model is `ATLAS_FRAME_SLICE_LLM` (default `gpt-5.5`) with
reasoning `ATLAS_FRAME_SLICE_REASONING` (default `medium`).

Checks worth knowing:

- Shot count is exact (`chapters x shots_per_chapter`); a dialogue needs at least two
  library characters and at least 4 shots; at most **60%** of shots may be `speaking`.
- Asset names are short, exact, and **repeated word for word** in every frame prompt, so
  the image model draws the same object each time.
- **Line budget** depends on `clip_seconds` (see `LineBudget`). At 5 s: character lines
  7 to 10 words (lip-synced speech runs about 2 words/s, so 10 words fill the clip),
  narrator lines 8 to 11 words (2.5 words/s, with a 0.5 s lead-in and 0.3 s tail).
  Thai is counted in letters / 5, not by spaces.
- Source outline: a document over 240k characters is first digested in 30k-character
  sections (4 in parallel); numbers in the plan must appear in the source or the
  plan is rejected (catches invented figures). Content that does not fit is returned
  in `left_out`, never stretched.

### 3.2 Making the video (stages)

| UI step          | Endpoint                                                                        | Stage / what happens                                                                                     | External service                                |
| ---------------- | ------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| 1 Storyboard     | `POST /projects`, `PUT /projects/{id}`                                          | Save the manifest, validated by the script's own `load_manifest`. Copies library photos into the project | none                                            |
| 2 Frames         | `POST /projects/{id}/sheet`, `/frames`, `POST /frames/{scene}/{phase}` (upload) | `sheet` then `frames`. See §5                                                                            | OpenAI `gpt-image-2`; ComfyUI for `gpt_minimax` |
| 3 Render         | `POST /projects/{id}/render`                                                    | Two H3 FL2VA clips per shot. See §6                                                                      | GPU `sd-server`                                 |
| 4 Voices         | `GET /voices`, `POST /voice`, `POST /narrate`                                   | Character voice swap, narrator text-to-speech. See §7                                                    | ElevenLabs                                      |
| 4b Sound effects | `POST /sfx`                                                                     | Optional. See §8                                                                                         | OpenAI vision, Stable Audio Open on GPU         |
| 5 Assemble       | `POST /assemble`                                                                | ffmpeg cut, audio mix, subtitles. See §9                                                                 | none (local)                                    |

Other endpoints: `GET /defaults` (examples and **capabilities**), `GET /projects`,
`GET /projects/{id}` (manifest plus per-shot status), `GET /characters` and
`/characters/{id}/image` (character library), `GET /files/{id}/{path}` (PNG, WebM, MP4,
HTML, TXT only).

## 4. The manifest (`manifest.json`)

One file per project. Written by `ProjectIn` in [frame_slice.py](../app/frame_slice.py)
and checked by `load_manifest` in the script (so the UI and the CLI accept exactly the
same files). To write one by hand, copy
[bench/examples/h3_three_frame_example.json](../bench/examples/h3_three_frame_example.json).

```json
{
  "style": "text added to every image and video prompt",
  "look": "illustrated | realistic | slides",
  "language": "English",
  "format": "narrated | presenter | dialogue",
  "clip_seconds": 5,
  "voices": { "narrator": "<elevenlabs voice id>", "Ana": "<voice id>" },
  "library": { "Ana": "<character library id>" },
  "sheet": {
    "palette": "...",
    "characters": [],
    "props": [],
    "backgrounds": []
  },
  "brief": "...",
  "audience": "...",
  "visual_style": "...",
  "scenes": [
    {
      "id": "s1",
      "title": "...",
      "beat": "what this shot teaches",
      "kind": "speaking | action | visual",
      "voice": "narrator | <character>",
      "start": "...",
      "middle": "...",
      "end": "...",
      "motion_a": "...",
      "motion_b": "...",
      "line_a": "...",
      "line_b": "...",
      "characters": ["Ana"],
      "shape": "pair",
      "upload": ["start", "end"],
      "video_prompt_a": "...",
      "video_prompt_b": "..."
    }
  ]
}
```

What the shot fields mean:

| Field                   | Purpose                                                             |
| ----------------------- | ------------------------------------------------------------------- |
| `start`                 | Composition and object positions at the beginning                   |
| `middle`                | A visibly different action state halfway through                    |
| `end`                   | A visibly different finishing state                                 |
| `motion_a` / `motion_b` | What moves from start to middle / middle to end                     |
| `title`                 | Review-gallery heading only; H3 is prompted to avoid rendering text |

Describe object counts, layout and what must stay unchanged. For charts, describe the
change in bars or lines without inventing numbers. A shot defaults to two 5-second
renders, so six shots give about one minute.

Validation rules that bite:

- Scene ids: letters, digits, `_`, `-`; unique.
- `style` may be empty only when every frame and every video prompt is user-supplied.
- `library` maps a name to a character-library id. Two names that differ only by case
  or punctuation are rejected. `scene.characters` must be names from `library`.
- `look: slides` needs **exactly one** library character (the presenter).
- A `pair` shot needs `upload: ["start","end"]` and `video_prompt_a`.
- `video_prompt_a/b` are sent to the video model **exactly as written**; without them
  the template prompt is used and needs `motion_a/b`.

Validate without spending anything:

```bash
python bench/h3_three_frame_pipeline.py validate --manifest bench/examples/h3_three_frame_example.json
```

### Starting from your own frames and prompts

You do not have to start at the image stage. Per shot you can supply your own frames
and video prompts and go straight to `render`:

- `"shape": "pair"` makes a shot with only a start and an end frame and one clip.
- `"upload": ["start", ...]` on a normal shot lists the frames you provide. The `frames`
  stage keeps them and only generates the others.
- `video_prompt_a` / `video_prompt_b` replace the template prompt.
- Frames are plain PNGs in `images/<scene>_<start|middle|end>.png`; the UI converts any
  image you upload into that file.

```json
{
  "scenes": [
    {
      "id": "shot01",
      "shape": "pair",
      "upload": ["start", "end"],
      "video_prompt_a": "The mascot walks to the right while the lightbulb lights up."
    }
  ]
}
```

In the UI: step 1 "+ Add shot from my own start and end frames", save, upload the two
images in step 2, render in step 3. To try another prompt, edit it, choose "Update
project", and render with "replace existing clips" ticked.

## 5. Frames

Each shot's frames form a chain: **start**, then **middle** is an edit of start, then
**end** is an edit of middle. Shots do not depend on each other, so they run in
parallel (`workers`, default 4, max 8); the three frames inside a shot stay sequential.

```bash
# preview the image-call plan (free)
python bench/h3_three_frame_pipeline.py frames --manifest <manifest>
# generate (paid)
python bench/h3_three_frame_pipeline.py frames --manifest <manifest> --execute
```

Needs `HEYHI_OPENAI_API_KEY` or `OPENAI_API_KEY` in the environment or the repo `.env`.
Defaults: `gpt-image-2`, `1536x864`, medium quality (`--image-model`, `--image-size`,
`--image-quality`). `--style-reference path.png` guides every start frame, but cannot
be combined with a `sheet` or a `library`.

- **Sheet (optional).** Add a `sheet` to the manifest (see
  [h3_sheet_example.json](../bench/examples/h3_sheet_example.json)): a `palette` text plus
  lists of `characters`, `props`, `backgrounds`. `sheet --execute` generates
  `images/style_sheet.png`; to redo it, delete the PNG and rerun. Once a manifest has a
  `sheet`, `frames --execute` refuses to run until it exists. Every start frame then
  references it (palette, line weight, characters and props are reused, its layout is
  not). Dependency graph: `sheet -> every start -> every middle -> every end`, so wall
  time is four image calls deep instead of three per shot.
- **Frame engines** (`frame_engine` / `--frame-engine`):
  - `gpt`: every frame on OpenAI `gpt-image-2`.
  - `gpt_minimax`: sheet and start frames on OpenAI; **middle and end** (the edits) on
    MiniMax H3-Image through ComfyUI. Needs `H3_COMFY_URL` reachable. `minimax_megapixels`
    1/4/8/16/24 (default 4) and `minimax_enhance` (MiniMax's prompt writer looks at the frame and
    rewrites the edit prompt).
- **Library characters.** Real photographs from the character library are copied into
  the project (`characters/`) on save and attached to the start frame of every shot
  where they appear. The model draws where they stand and what they do, not who they are.
- **Slides look.** The first slide is the **anchor**: it is generated alone and first,
  with the presenter in a round bubble bottom-right. Every other slide is drawn without
  a person and the anchor's bubble is **pasted in by code**, so the presenter never
  drifts between slides.
- **Your own frames.** `POST /frames/{scene}/{phase}` converts any uploaded image to the
  PNG the pipeline expects. A frame listed in `upload` that is missing is reported,
  never generated.
- **Regenerating.** Existing frames are kept. Use `replace` (deletes the selected
  shots' frames first). To fix one frame by hand, replace its PNG in `images/`.
- **Regenerating one frame.** Every generated frame has a **Regenerate** button, and the
  prompt it was drawn from is shown under the scene (a start frame: the GPT prompt; a
  middle or end frame: the edit instruction MiniMax gets, plus the full GPT prompt).
  `POST /projects/{id}/frames/{scene}/{phase}/regenerate` draws that one frame: a start
  frame on GPT, a middle or end frame on MiniMax H3-Image as an edit of the frame before
  it. The prompt box under each scene is editable: send your own wording with the `prompt` field
  (`--prompt` on the command line, with one `--scene` and a `--phase`), and it replaces the written
  prompt for that one regeneration. The old frame is put back if the new one fails. A frame you
  uploaded is refused.
  On the command line this is `frames --scene s1 --phase middle --frame-engine gpt_minimax`
  after deleting that PNG. The frames after it are **not** redrawn, so a later frame can
  still refer to the old one: regenerate them too if they should follow it.
- **Editing a start frame.** Beside Regenerate, a start frame has **Edit image**: it changes the
  picture you have instead of starting something new. GPT gets the current start frame as its
  reference (Image 1) and only the change you wrote in the "Edit this image" box under the scene.
  `POST /projects/{id}/frames/{scene}/start/edit` with `{"instruction": "..."}`; on the command line
  `frames --scene s1 --phase start --edit-from <current png> --prompt "<the change>" --execute`.
  Like Regenerate, the old frame is put back if it fails. Middle and end frames are already edits of
  the frame before them, so they only have Regenerate.
- **Failures.** If one shot fails, the other shots' paid frames are kept and a rerun
  resumes.
- **Review.** `review` writes `review.html`, a gallery of all frames and motions.
  **Inspect it and replace any bad frame before GPU rendering.**

  ```bash
  python bench/h3_three_frame_pipeline.py review --manifest <manifest>
  ```

## 6. Render (MiniMax H3)

For each half, the start image goes in as `init_image` and the end image as
`end_image` to the FL2VA `sd-server` (`MINIMAX_H3_FL2VA_URL`, or `MINIMAX_H3_URL`; or
pass `--server-url`). Defaults: **768P, 12 steps, seed 900** (`seed + shot_index*2 +
half`); override with `--resolution`, `--steps`, `--seed` (or in the UI's Render step).
Use `--steps 4` only if the server loads the turbo LoRA. `--seconds` defaults to the
manifest's `clip_seconds`.

```bash
python bench/h3_three_frame_pipeline.py render --manifest <manifest> --execute
python bench/h3_three_frame_pipeline.py render --manifest <manifest> --scene s1 --execute   # one shot
```

Prompt by kind:

- `action` / `visual`: the template with Picture 1 and Picture 2, the style, and the
  motion text.
- `speaking`: the speech form H3 expects, with the line inside `<d>[en] ...</d>` tags, a
  locked camera, and "after the line ends, the lips stay closed". Dialogue speaks to the
  person they face, otherwise to camera. Errors if the shot has no line or no speaker.
- The exact prompt is saved to `prompts/<scene>_<half>.txt`.

Operational facts:

- Clips are written to `clips/<scene>_<half>.webm`, via a `.part` file and an atomic
  rename, so a cut-off run never leaves a half clip that counts as rendered. A rerun
  skips finished clips.
- It is slow: about 12 minutes a clip at 768P, so a 15-shot storyboard is 6 to 10 hours.
  The API timeout is 14 hours and only one stage runs per project at a time (409
  otherwise).
- **Render one shot first** and inspect several frames inside each WebM (charts, hands,
  faces) before running the rest. To redo a clip, delete only that WebM, or tick
  `replace`; keep the approved PNGs.
- H3 never renders readable text. In `slides` look the text is drawn in the frames;
  in other looks subtitles are burned in at the end.

### Running the GPU stage on the box

The usual route is the UI/API talking to a running `sd-server`. If you run the script
on the GPU box itself, copy the approved frames and scripts there first. Adjust host
and paths for your installation; see also the box notes in your own setup docs.

```bash
run=_storage/h3_three_frame_runs/<project>
host=<user>@<gpu-host>; project=/home/<user>/projects/minimax-h3
ssh $host "mkdir -p $project/bench $project/inputs/demo"
scp bench/h3_three_frame_pipeline.py bench/run_h3_bf16.py <manifest> "$host:$project/bench/"
scp -r "$run/images" "$host:$project/inputs/demo/"
```

**Local `sd-cli` route** (no server URL configured, GPU box only): the script runs
`bench/run_h3_bf16.py` per half with the FL2VA Q4 GGUF
(`/srv/models/minimax/gguf/minimax_h3_fl2va_pruned-Q4_K.gguf`) and the turbo LoRA
(`/srv/models/minimax/turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors`),
4 steps. The two 48 GB GPUs are used as separate devices, not pooled; change placement
with `--backend` and `--max-vram`. Without `--execute` it only prints the commands.
Copy the WebMs back with `scp -r "$host:$project/inputs/demo/clips" "$run/"`.

## 7. Voice

H3's own audio never reaches the final video.

- **`voice`** (speaking shots). Take the clip's audio, mute any stray fragment before the
  line, convert it with **ElevenLabs speech-to-speech** to the character's voice
  (timing is kept, so lip-sync still matches), and pad or cut to exactly `clip_seconds`
  into `voice/<scene>_<half>.wav`. The video is **not trimmed**: every clip still ends on
  its approved last frame. Needs a voice for every speaking character in `voices`.
- **`narrate`** (every other shot). **ElevenLabs text-to-speech** with the narrator voice
  (`voices.narrator`), each take given its neighbouring lines as context so the
  separate takes sound like one read. Cuts the breath or click after the last word,
  starts 0.5 s into the clip, fades out, leaves 0.3 s at the end. A take longer than the
  free room is sped up by at most 1.25x; beyond that it errors and the line must be
  shortened. Output `narration/<scene>_<half>.wav`. `replace` re-voices.
- `GET /voices` lists the account's voices with a free `preview_url` sample.

```bash
python bench/h3_three_frame_pipeline.py voice   --manifest <manifest> --execute
python bench/h3_three_frame_pipeline.py narrate --manifest <manifest> --execute
```

## 8. Sound effects (optional)

Decided **after** the clips are rendered, **from** the clips, and the timing is
measured, never guessed by a model. Effects are a separate track made from text with
Stable Audio Open on the GPU (free) or with ElevenLabs text-to-sound-effects (paid per
sound, no GPU; `provider: elevenlabs` in the API, `--sfx-provider elevenlabs` in the script,
a drop-down in the panel). In the UI the **Sound effects** panel appears under step 4
once clips exist.

1. **Measure.** [sfx_motion.py](../app/clients/sfx_motion.py) reads each clip at 12 fps and
   compares neighbouring frames. A run of changed frames is one _movement_, with a start,
   a length, a strength and the area it covers. A lip-sized flicker is below the
   threshold. Free. To see what it finds: `python -m app.clients.sfx_motion clip.webm`.
2. **Look.** A vision model (`ATLAS_SFX_CLIP_MODEL`, else `ATLAS_FRAME_SLICE_LLM`, else
   `gpt-5.5`; one call per clip) is shown three whole frames and, for each movement, the
   changed area before, during and after plus the whole picture. For each it says what
   moves (size, material, direction, speed), then either **no sound** (a person talking
   or gesturing, a camera drift, a shimmer) or what that movement would sound like,
   plus one **ambience** for the place. **It never gives a time**: each sound starts at
   its movement's measured start and lasts as long as it (plus a 0.4 to 2 s tail). The
   prompt holds principles (size sets weight and pitch, speed sets how sudden, material
   sets texture), not a list of sounds. It is also told the look, the shot's kind, what
   the script meant to show (as a hint only) and the line spoken over the clip. The
   decision and the measurements are saved in `sfx/<scene>_<half>.plan.json`, so a clip
   is watched once. A slide with no movement is silent without any call.
3. **Make.** Stable Audio Open (or ElevenLabs, [sfx_elevenlabs_client.py](../app/clients/sfx_elevenlabs_client.py): 0.5 to 30 s per call, no seed) makes each sound (an ambience as long as the clip, a
   one-off 2 s then cut to the movement's length) and mixes them into
   `sfx/<scene>_<half>.wav`, exactly `clip_seconds` long: ambience under the whole clip at
   half level, each one-off starting at its movement's start (found by listening for the
   take's onset). One batch, one model load.

| It looks at         | What changes                                                                                                                                                                   |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `look: illustrated` | Cartoon sound design: light, stylised, a little exaggerated. Never realistic foley                                                                                             |
| `look: realistic`   | Natural recorded foley and room sound. Cartoon sounds are dropped                                                                                                              |
| `look: slides`      | Clean motion-graphics sound per moving element (panel sliding in, bar growing, line drawn, text fading in), from what it is and how it moves. Never the presenter. No ambience |
| style and subject   | A serious subject (security, safety, health, money, compliance) gets restrained, low sounds, even in a cartoon look                                                            |
| each shot's `kind`  | `speaking`: only quiet room tone or small physical sounds. `action`: the sounds of what happens, landing with it. `visual`: the sound of the thing shown                       |

**Only what can be trusted is kept.** A sound is dropped, with its reason saved in the
plan and shown in the UI, when: the model says that movement has no sound or has low
confidence; the movement starts within 0.5 s of the clip's end (one that starts before
0.3 s is kept, with its sound placed at 0.3 s); the description is speech or music; in a
photographic video, it is a cartoon sound; it sits within 0.4 s of another; or it would
be a seventh in one clip. **A clip with nothing trusted stays silent**: no sound beats a
wrong one. To decide a clip again use _Watch and make every effect again_ (or delete its
plan and effects file).

```bash
python bench/h3_three_frame_pipeline.py sfx --manifest <manifest> --output-dir <run> --execute
```

Without `--execute` it lists what will be watched, or what was decided. It needs the
clips rendered first and fails before any paid call if one is missing. A second GPU is
not needed (pin one with `CUDA_VISIBLE_DEVICES`). Measured on an RTX PRO 5000: about 2 s
for a 5 s sound at the default 50 steps (`--sfx-steps`); 100 steps sounded the same.

The model needs torch and diffusers, which the Atlas environment lacks, so it runs in a
worker process:

| Variable                   | Meaning                                                                                                |
| -------------------------- | ------------------------------------------------------------------------------------------------------ |
| `STABLE_AUDIO_OPEN_DIR`    | model folder in diffusers layout, default `/srv/models/stable-audio-open`                              |
| `STABLE_AUDIO_OPEN_PYTHON` | a Python with torch, diffusers 0.32.2, transformers 4.46.3 and soundfile; default the app's own Python |

The model is gated: accept its licence on Hugging Face (`stabilityai/stable-audio-open-1.0`)
and `hf download` it. It is under the Stability AI Community License (free below US$1M
yearly revenue). The server process must be in the group that owns the model folder
(`sharedfolder` on the box): a process started before the user was added to the group
cannot read it, and the UI's button stays disabled (`capabilities.sfx_model` false).

**Not measured yet on real clips:** how well the thresholds separate slide animation
from presenter motion, and how the sounds come out. Check `sfx_motion` and the plans
(`events` is the measurement) on a first run.

## 9. Assemble

`assemble` is local ffmpeg (install it so `ffmpeg` is on the PATH). For each half: trim
to `clip_seconds`, 24 fps, scale to the final size (`--output-resolution`: 720P = 1280x720 by default, or 1080P = 1920x1080), then concatenate. The video model's own
audio is dropped. Audio, all placed at each half's start:

| Layer         | Source                                                                                 | Level                                                                                                                           |
| ------------- | -------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| Speech        | `voice/*.wav` and `narration/*.wav`, or one uploaded full-length narration (`--voice`) | 1.0                                                                                                                             |
| Sound effects | `sfx/*.wav`                                                                            | `--sfx-volume`, default 0.2 (0.35 was too loud), **ducked by a compressor keyed on the speech**, so effects can also play alone |
| Music         | uploaded file (`--music`), looped                                                      | `--music-volume`, default 0.10                                                                                                  |

```bash
python bench/h3_three_frame_pipeline.py assemble --manifest <manifest>            # print the command
python bench/h3_three_frame_pipeline.py assemble --manifest <manifest> --execute  # write final/video.mp4
python bench/h3_three_frame_pipeline.py assemble --manifest <manifest> --music m.mp3 --music-volume 0.10 --execute
```

- **Subtitles:** `--subtitles boxed` (default), `ass`, `libass`, `drawtext`, `auto` or
  `none`; the UI has a select. Burned in with the studio's renderer
  ([renderer.py](../app/pipeline/renderer.py)): same rounded box, wrapping, minimum
  length, cue merging and per-language font. **One caption per spoken half**: that
  half's `line_a`/`line_b`, from the first to the last word **measured on the audio
  file** (no per-phrase timings here, so a two-sentence line is one caption). A half
  with no line or no audio gets none. `final/subs.srt` and `final/video_no_subtitles.mp4`
  are kept.
- Music needs some other audio (speech or effects) so the track has a defined length.
- It refuses to overwrite `final/video.mp4`: move it aside, or use `replace` in the API.
- You can add sound to an already-rendered project: run `sfx`, then `assemble` with
  `replace`.
- Exact on-screen titles belong in a later edit, as the video model never renders
  readable text.

## 10. Project directory

Root is `ATLAS_FRAME_SLICE_ROOT` (default `_storage/h3_three_frame_runs`), one folder
per project, id `fs_xxxxxxxx` (a CLI run uses the manifest's name instead).

```
fs_xxxxxxxx/
├── manifest.json
├── characters/        library photographs (PNG)
├── images/            style_sheet.png, <scene>_<start|middle|end>.png
├── prompts/           the exact video prompt sent for each half
├── clips/             <scene>_<a|b>.webm
├── voice/             converted character voices
├── narration/         narrator takes
├── sfx/               <scene>_<half>.wav and .plan.json
├── inputs/            uploaded voice.* and music.*
├── final/             video.mp4, video_no_subtitles.mp4, subs.srt
├── review.html
└── cost_log.jsonl     one priced record per image (shown in the project status)
```

Everything is resumable because stages keep what already exists. Use a fresh output
directory for a new experiment so earlier runs are preserved.

## 11. Configuration

| Variable                                               | Used for                                                      |
| ------------------------------------------------------ | ------------------------------------------------------------- |
| `HEYHI_OPENAI_API_KEY` (or `OPENAI_API_KEY`)           | Authoring, images, sfx vision. Also read from the repo `.env` |
| `HEYHI_ELEVENLABS_API_KEY`                             | Voices and narration                                          |
| `MINIMAX_H3_FL2VA_URL` (or `MINIMAX_H3_URL`)           | The H3 render server                                          |
| `H3_COMFY_URL`                                         | ComfyUI for the `gpt_minimax` engine                          |
| `ATLAS_FRAME_SLICE_LLM`, `ATLAS_FRAME_SLICE_REASONING` | Authoring model (`gpt-5.5`, `medium`)                         |
| `ATLAS_SFX_CLIP_MODEL`                                 | Sound-effect vision model                                     |
| `STABLE_AUDIO_OPEN_DIR`, `STABLE_AUDIO_OPEN_PYTHON`    | Sound-effect model folder and its Python                      |
| `ATLAS_FRAME_SLICE_ROOT`                               | Where projects are stored                                     |

`GET /frame-slice/defaults` returns `capabilities` (`image_api_key`, `minimax_image`,
`voice_api_key`, `gpu_render`, `sfx_model`, `ffmpeg`). The UI disables a button when its
capability is false, and the API answers **503** if you call it anyway.

HTTP status codes: **409** wrong order or the project is busy, **422** bad input,
**502** an upstream model call failed or kept returning unusable output, **503** this
machine is not set up for the stage, **413/415** for the outline's file.

## 12. Cost

Image calls are recorded per file in `cost_log.jsonl` from the API's token usage
(`app/costs.py`, layer `L4`), and the project status returns the cost per frame and
in total. Rates are data in `PRICING`, last checked 2026-08-01. Not tracked: the
authoring LLM calls, ElevenLabs, and GPU time.

## 13. Testing

```bash
<conda env python> -m pytest tests/test_frame_slice*.py tests/test_frame_engines.py
```

Use the conda interpreter; system Python does not have the dependencies. External
services are replaced through injectable arguments (`client=`, `minimax=`, `sts=`,
`tts=`, `sfx=`, `watcher=`), so no test spends money. The stages run as subprocesses in
production, so API tests check the arguments passed rather than the work done.

Manual checks before calling a video done:

- Review all start, middle and end images at full size; the action must be visible
  between each pair, and every image must be the same 16:9 resolution.
- Inspect several frames inside each WebM, especially charts, hands and faces. Good
  keyframes do not prove faithful motion.
- Verify the final video and play it with audio:
  `ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1 final/video.mp4`
