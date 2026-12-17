# Studio pipeline ("Default" mode)

How a `.txt` training document becomes a finished, narrated video through the
`/pipeline/*` API and the `/studio/` UI. This is the first pipeline in the repo and
the one the other two (PDF review, Frame slice) borrowed from.

> Handover summary, written from the code on 2026-12-16 (branch
> `feature/sfx-motion-first`). The deep reference is [architecture.md](architecture.md);
> this page is the map, the run instructions and the list of what is unfinished.
> Test suite at that date: 647 tests pass, none of them touch a real provider.

---

## 1. What it does

A user gives a source document and a config (language, audience, depth, style,
objective, blueprint type). An LLM **director** turns that into `blueprint.json`:
a scene list with a script, prompts and routing. The user then casts library
characters and voices, and the pipeline generates images, one video clip per scene,
replaces the model's voice with a consistent one, adds music, and renders
`final.mp4` with transitions and subtitles.

Two blueprint types: `opening` (title card + opening B-Roll, then topic groups) and
`summary`. Every group of speaking scenes has **one character**; B-Roll scenes
separate groups and carry no speech.

## 2. The flow

| #   | Layer | Endpoint                           | Does                                                                             | Spends                         |
| --- | ----- | ---------------------------------- | -------------------------------------------------------------------------------- | ------------------------------ |
| 1   | L1    | `POST /pipeline/config`, `/upload` | Make a run, store config, attach `source.txt` (UTF-8 `.txt` only)                | nothing                        |
| 2   | L2    | `POST /pipeline/direct`            | Director writes `blueprint.json`; validator feeds errors back and retries        | LLM tokens                     |
| 3   | L3    | `POST /pipeline/select`            | Map placeholder characters to library characters and voices; patch the blueprint | nothing                        |
| 4   | L4    | `POST /pipeline/assets`            | Backgrounds, then one start frame per group (gpt-image-2)                        | image tokens                   |
| 5   | L5+L6 | `POST /pipeline/scenes`            | One scene at a time: video clip, then voice conversion and trim, then the next   | GPU time (or Veo) + ElevenLabs |
| 6   | L7    | `POST /pipeline/music`             | Background bed from `music_style` (Lyria, about 30 s)                            | Lyria                          |
| 7   | L8    | `POST /pipeline/render`            | Merge, title, transitions, subtitles, music mix                                  | nothing (local ffmpeg)         |

Free read-only endpoints for the UI: `GET /pipeline/status`, `/runs`, `/blueprint`,
`/files/{run_id}/{path}`, `/characters`, `/characters/{id}/image`, `/audios`,
`/audios/{id}/sample`, and `/cost` (spend by layer and model).

The UI at `/studio/` has seven steps in the same order: config and run picker,
director, cast, assets, scenes, music, render. It is vanilla JS in `web/studio/`.

Why the order and the file checks matter (the run directory is the state; every
`409` is a missing file) is explained in
[architecture.md §1](architecture.md#1-the-shape-of-the-thing).

## 3. Where the code is

| Concern                                                 | File                                                                               |
| ------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| Endpoints, preconditions, error mapping                 | `main.py`                                                                          |
| Schemas (blueprint v3 and request models)               | `app/schemas.py`                                                                   |
| Director prompt, validator, retry loop, routing grammar | `app/pipeline/director.py`                                                         |
| Placeholder to library patching                         | `app/pipeline/patch_blueprint.py`                                                  |
| Library loading                                         | `app/libraries.py`                                                                 |
| Images                                                  | `app/pipeline/image_gen.py`                                                        |
| Scenes (L5 and L6 loop)                                 | `app/pipeline/scene_gen.py`                                                        |
| Voice conversion                                        | `app/pipeline/sts_elevenlabs.py` (default), `app/pipeline/external_tts.py` (Azure) |
| Music                                                   | `app/pipeline/music_gen.py`                                                        |
| Render                                                  | `app/pipeline/renderer.py`                                                         |
| Spend                                                   | `app/costs.py` (rates in `PRICING`, explained in [../cost.md](../cost.md))         |
| Every external API                                      | `app/clients/`                                                                     |
| UI                                                      | `app/studio_ui.py`, `web/studio/`                                                  |

Shared with the other pipelines, so changing them affects more than the studio:
`app/utils/ffmpeg_utils.py`, `app/costs.py`, `app/libraries.py`, the subtitle
helpers `fit_cue` and `write_srt` in the renderer, `app/utils/start_frame.py`,
`app/utils/chroma_composite.py`.

## 4. Key Product Decisions

- **Default video model is MiniMax H3 on the company GPU** (`video_provider=minimax_h3`,
  `MINIMAX_H3_URL`, reached over Tailscale). Veo is the `gemini` option. The original
  design document (`../CLAUDE.md`) still says Veo, Azure TTS and `keyframe`.
- **Default voice path is ElevenLabs speech-to-speech**, not Azure. It keeps the
  source timing, so lip-sync survives. Azure re-times phrases and needs the diarizer.
- **Scenes cannot run in parallel.** A continuing scene is seeded with the last frame
  of the previous scene _after_ it was voiced and trimmed.
- **B-Roll is silent.** Its audio is stripped when the clip is saved.
- **Resume vs force.** `resume=true` keeps what is on disk and generates the rest;
  `force=true` regenerates everything; both together is a `422`. Resume looks at file
  existence only, so after editing a prompt use `force`.
- **`blueprint.json` is not exactly what the LLM returned.** `main.run_director`
  post-processes it (opening length, style type). Re-running the director deletes the
  placeholder snapshot and the selection.
- **Characters are never generated.** The library image is a reference for the start
  frame, so consistency is library image to start frame to clip, and neither hop is
  checked ([open-questions #15](open-questions.md)).

## 5. Running it

```bash
# from the repo root, with the project's conda env (system python lacks the deps)
uvicorn main:app --port 8000
# open http://localhost:8000/  then choose Default, or go straight to /studio/
pytest
```

Environment, keys, the character and audio libraries and troubleshooting are in
[setup-and-run.md](setup-and-run.md). A walkthrough of three finished runs, with
every intermediate file, is in [examples/README.md](examples/README.md).
