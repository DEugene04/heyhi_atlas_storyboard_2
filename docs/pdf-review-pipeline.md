# PDF review pipeline ("Presentation" mode)

How a slide deck (PDF) becomes a narrated video with an AI presenter beside the
slide, and which file does what.

---

## 1. What it does

A reviewer uploads a PDF. The system drafts a script (one scene per slide),
crops the useful figure from each slide, builds one AI presenter standing in a
generated room, and generates one short video per scene on the company GPU
(MiniMax H3). The slide crop is composited onto a green panel in the clip, the
voice is replaced by a chosen ElevenLabs voice, and ffmpeg stitches everything
into `final.mp4` with subtitles and optional music.

It is **human-gated**: every paid step (OpenAI, GPU, ElevenLabs, Lyria) is a
button the reviewer presses. Nothing runs automatically after import except the
script draft.

It is separate from the "Studio" (Default) pipeline in `docs/architecture.md`
but reuses its voice, music and render layers unchanged.

## 2. Where the code is

| File                                                                                                               | Role                                                                                                          |
| ------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------- |
| [app/pdf_review.py](../app/pdf_review.py)                                                                          | The whole backend: one FastAPI router, prefix `/pdf-review` (~2000 lines)                                     |
| [web/pdf_review/](../web/pdf_review/)                                                                              | UI: `index.html`, `app.js`, `styles.css`. Vanilla JS, no build step                                           |
| [app/utils/start_frame.py](../app/utils/start_frame.py)                                                            | Builds the start frame (cut-out character + background + green panel) and verifies it                         |
| [app/utils/chroma_composite.py](../app/utils/chroma_composite.py)                                                  | Finds the green panel in the clip and composites the slide crop onto it                                       |
| [app/utils/presenter_prompt.py](../app/utils/presenter_prompt.py)                                                  | The scene prompt sent to H3 (language-aware)                                                                  |
| [app/clients/video_minimax_h3_client.py](../app/clients/video_minimax_h3_client.py)                                | Talks to the H3 GPU server                                                                                    |
| [app/pipeline/sts_elevenlabs.py](../app/pipeline/sts_elevenlabs.py)                                                | Speech-to-speech voice swap + trim (shared with Studio)                                                       |
| [app/pipeline/music_gen.py](../app/pipeline/music_gen.py), [app/pipeline/renderer.py](../app/pipeline/renderer.py) | Music and final render (shared with Studio)                                                                   |
| [tests/test_pdf_review.py](../tests/test_pdf_review.py)                                                            | 32 tests; external services are replaced through the `_image_client`, `_voice_clients`, `_music_client` seams |

Mounted in [main.py](../main.py) (`app.include_router(pdf_review_router)`).
The UI is served at `GET /pdf-review/`.

## 3. The flow

```
PDF ─▶ import ─▶ script ─▶ crops ─▶ character ─▶ background ─▶ start frame
                                                                   │
        final.mp4 ◀─ render ◀─ (music) ◀─ voice+trim ◀─ H3 clip ◀──┘
                                                   ▲        + slide composite
                                                   └─ voice chosen
```

| UI step           | Endpoint(s)                                                                                                                              | What happens                                                                                                                                                                                                                                                  | External service                                  |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| 01 Source         | `POST /import-url`, `POST /import-file`                                                                                                  | Download/accept the PDF (max 100 MB, 250 pages, must start `%PDF-`). PyMuPDF renders a JPEG thumbnail per page and extracts text; `visual_score = images*3 + min(drawings,12)`. Writes `project.json`                                                         | none (S3 / CloudFront URLs only)                  |
| 02 Script         | `POST /draft-ai`, `POST /regenerate-section`                                                                                             | OpenAI writes exactly **one section per selected slide**. Validated and retried up to 3 times: sections must match the page list in order, each narration within the length cap. `/draft-local` (free, extractive) still exists but the UI no longer calls it | OpenAI                                            |
| 03 Scenes         | (client side)                                                                                                                            | One scene per section; duration derived from narration (section 5)                                                                                                                                                                                            | none                                              |
| 04 Visuals        | `POST /auto-crops`, `POST /apply-crops`                                                                                                  | Pick the figure on each slide to show beside the presenter (section 4)                                                                                                                                                                                        | OpenAI only when a slide has 2+ candidate figures |
| 05 Character      | `POST /generate-character`, `/regenerate-character`, `/generate-background`, `/compose-start-frame`, `GET /voices`, `POST /select-voice` | See below                                                                                                                                                                                                                                                     | OpenAI + gpt-image-2, ElevenLabs                  |
| 06 Preflight      | `POST /preflight`, `POST /generate-scene` (per scene)                                                                                    | Lock the plan, then generate each scene                                                                                                                                                                                                                       | GPU (H3), ElevenLabs, Gemini                      |
| 07 Music + render | `POST /suggest-music-prompt`, `/generate-music`, `/remove-music`, `/render`                                                              | Optional background track, then stitch                                                                                                                                                                                                                        | OpenAI, Lyria; render is local ffmpeg             |

Step 05 in detail:

1. **Character**: OpenAI describes an ideal presenter from the script, then
   gpt-image-2 renders it 9:16 (`characters/generated_character.png`). A user
   upload (`POST /import-character`) is the alternative.
2. **Background**: OpenAI describes an empty room, gpt-image-2 renders it 16:9
   (`backgrounds/generated_background.png`). An image-library file whose name
   starts with `background` (see `GET /backgrounds`) can be used instead.
3. **Start frame** (`compose-start-frame`): **no image model**. The character is
   cut out and pasted onto the unmodified background (left side), and a flat
   `(0,255,0)` square is drawn on the right. `verify_start_frame` checks the key
   colour is flat and the background is untouched before the file is saved. The
   exact background pixels are saved to `start_frames/background.png` because the
   slide is later composited against them.
4. **Voice**: one ElevenLabs voice for the whole project.

### Generating one scene (`POST /generate-scene`)

This is the long step. In order:

1. Preconditions are checked **before** the GPU job starts: a voice is chosen,
   the voice clients can be built, the start frame and its background exist.
2. H3 generates the clip from the start frame (first-frame-to-video) using
   `first_frame_scene_prompt(narration, language)`. Clip length follows the
   narration. Optional `seed` (logged either way) and `turbo` (4-step LoRA).
   Raw output: `videos/<scene>_raw.mp4`.
3. If the scene has a crop, `composite_video` chroma-keys the green panel and
   puts the crop there: `videos/<scene>.mp4`. If compositing fails, the raw clip
   is copied through and `composited` is `false` (the UI shows this).
4. Studio's voice layer converts H3's speech to the chosen ElevenLabs voice,
   gets word timings (Gemini diarizer) and trims the clip to the end of speech:
   `scenes/<scene>.mp4`. This is what the renderer uses.
5. Everything is recorded in `videos.json` (job id, seed, request body minus
   images, inputs, post-processing parameters) so a scene can be reproduced.

### Render (`POST /render`)

The project folder is treated as a Studio run folder: it writes `blueprint.json`
and `config.json`, then calls `render_merge_and_subs`. Every scene except the
last is marked `broll_role: "closing"` so a transition overlays each cut.
`subtitle_method` defaults to `boxed`. Music, if present, is looped by the
renderer. Output: `final.mp4`, `subs.srt`.

## 4. Choosing the crop (`/auto-crops`)

Coordinates always come from the PDF, never from a model:

1. Collect figure boxes the PDF already stores (raster images and vector
   drawings). Drop anything >= 90 % of the page (background) or < 0.4 %
   (bullets, rules), and anything centred in the top or bottom 8 % (header,
   footer).
2. Cluster boxes within 2 % of the shorter page side into figures.
3. 0 candidates: no crop (text-only slide). 1 candidate: use it, no model call.
   2+ candidates: draw the boxes numbered on the thumbnail and ask OpenAI to
   pick a number given the scene narration. If the model fails or picks none,
   fall back to the union of all candidates.

The `source` field on each result says which path was taken (`pdf`, `pdf+llm`,
`pdf-fallback`, `pdf+llm-fallback`, `none`). The constants are at the top of
`pdf_review.py` (`CROP_*`).

`/detect-crops` (no model), `/suggest-crops` (model estimates coordinates) and
`/select-visuals` (model shortlists slides) are earlier approaches. The UI no
longer calls them.

## 5. Scene length and the narration cap

Clip length = `max(4, min(15, floor(units / rate)))` seconds. English: words at
2.5 per second. Thai (no spaces): characters at an estimated 10 per second. The
clip is trimmed to where speech ends, so too short a length cuts words off while
too long only wastes GPU time. The cap is therefore `15 * rate` units
(37 English words) and is enforced on every draft and regeneration, with
`clip_narration` for the local draft. Language is free text from the UI;
Thai, Indonesian and English have explicit handling (`SPEECH_RATES`,
`presenter_prompt._ALIASES`).

## 6. Storage

Root: `ATLAS_PDF_REVIEW_ROOT` (default `_storage/pdf_review`). One folder per
project, id `pdf_<8 hex>`:

```
pdf_ab12cd34/
  settings.json  project.json  source.pdf  pages/page_001.jpg ...
  script.openai.json  script.local.json
  auto_crops.json  crops.json  crops/slide_001.png ...
  characters/generated_character.png  character.<ext>   (upload)
  backgrounds/generated_background.png
  start_frames/start_frame.png  start_frames/background.png
  preflight.json  videos.json
  videos/<scene>_raw.mp4  videos/<scene>.mp4  scenes/<scene>.mp4  tts/
  music_bg/track.mp3
  blueprint.json  config.json  final.mp4  subs.srt
```

There is no database. `GET /projects` and `GET /state` rebuild the UI from these
files (`_project_state`), so a project can be reopened after a restart and any
step redone. The `stage` shown in the project list is derived from which files
exist. Paths are contained: `_project_dir` validates the id against
`^pdf_[a-z0-9]{8}$` and `_safe_child` rejects `..` escapes.

## 7. Configuration

| Variable                                                                        | Used for                                                                        | Default                                    |
| ------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- | ------------------------------------------ |
| `OPENAI_API_KEY`                                                                | script, crop choice, character/background/music prompts, gpt-image-2            | required                                   |
| `OPENAI_PDF_MODEL`                                                              | text model for all of the above                                                 | `gpt-5.4-mini`                             |
| `ATLAS_PDF_REVIEW_ROOT`                                                         | project storage                                                                 | `_storage/pdf_review`                      |
| `ATLAS_IMAGE_LIBRARY_ROOT`                                                      | shared background images                                                        | `_storage/image_library`                   |
| `MINIMAX_H3_URL`, `MINIMAX_H3_FL2VA_URL`                                        | H3 servers (the first-frame mode uses the FL2VA one, falling back to the first) | none                                       |
| `ATLAS_H3_RESOLUTION`, `ATLAS_H3_STEPS`, `ATLAS_H3_TURBO`, `ATLAS_H3_TIMEOUT_S` | H3 sampling                                                                     | `480P`, 8, off, 1800 s                     |
| ElevenLabs / Gemini keys                                                        | voice swap, diarizer, Lyria                                                     | see `docs/setup-and-run.md` (studio setup) |
| `KIE_API_KEY`                                                                   | character images (kie.ai Nano Banana)                                           | none                                       |

Python packages this pipeline needs on top of the studio's: `PyMuPDF` (PDF text,
slide rendering, source-image crops) and `requests` (Kie requests, downloading a
public or presigned S3/CloudFront PDF). The `openai` package also serves its script
synthesis, visual-slide selection and crop-coordinate suggestions. Only the PDF is
fetched from S3; every run artifact is stored locally.

The GPU server itself (host, ports, launch flags, proxy gotchas) is not
documented in the repo.

## 8. Error conventions

`422` bad input, `409` a prior step is missing (e.g. no start frame yet),
`503` a service is not configured (missing key), `502` a service call failed.
Services are checked before paid work starts wherever possible.

## 9. Running it

```bash
# from root folder, using the project's conda env (system python lacks the deps)
uvicorn main:app --port 8000
# open http://localhost:8000/pdf-review/
pytest tests/test_pdf_review.py
```

See `docs/setup-and-run.md` for the environment and `.env` setup.
