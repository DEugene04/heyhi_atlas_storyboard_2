# Three-frame storyboard → MiniMax H3 video

This is a reusable **start → middle → end** workflow for educational scenes. It is a new variant of the case 1 animated-explainer workflow. The previously generated case 1 video used **start/end pairs**; this script adds a middle frame and splits each scene into two MiniMax FL2VA renders. It does not claim that H3 accepts three keyframes in one request.

## What the script does

1. Read a JSON storyboard. Each scene has text descriptions for its start, middle and end frames plus two motion descriptions.
2. Generate the start frame with GPT Image 2. Generate the middle as an edit of the start. Generate the end as an edit of the middle with the start also supplied for continuity. A supplied style image can guide the first frame.
3. Write `review.html` with all three frames and the intended motions. **Inspect it and replace any bad frame before GPU rendering.**
4. Run MiniMax H3 FL2VA twice per scene: start→middle and middle→end. The middle PNG is the exact shared boundary input for the two renders.
5. Trim each rendered half to a chosen length and join the clips. Optionally add an existing narration track and low-volume music.

The only images passed to MiniMax are the two boundary frames for each half. The prompt describes the motion between them. Image generation and video generation can still change details or introduce artifacts; review the actual rendered clips as well as the keyframes.

## Files to commit

- `bench/h3_three_frame_pipeline.py` — orchestration script.
- `bench/examples/h3_three_frame_example.json` — two-scene example to edit or copy.
- `bench/run_h3_bf16.py` — existing MiniMax `sd-cli` wrapper used by the orchestration script. This file is currently untracked in this workspace, so include it explicitly in your branch.
- `docs/h3-three-frame-pipeline.md` — this guide.

Generated PNG, WebM, HTML and MP4 files default to `_storage/h3_three_frame_runs/<manifest-name>/`, which `.gitignore` excludes. Never commit `.env` or API keys. Commit your own storyboard JSON under `bench/examples/` or another tracked location.

## 1. Prepare a storyboard

From the repository root, copy [`bench/examples/h3_three_frame_example.json`](../bench/examples/h3_three_frame_example.json) and edit its `style` and `scenes` fields. Keep each scene ID unique and limited to letters, digits, `_` and `-`.

For each scene, specify:

| Field | Purpose |
| --- | --- |
| `start` | Composition and object positions at the beginning. |
| `middle` | A visibly different action state halfway through. |
| `end` | A visibly different finishing state. |
| `motion_a` | What moves from start to middle. |
| `motion_b` | What moves from middle to end. |
| `title` | Review-gallery heading only; H3 is prompted to avoid rendering text. |

Describe object counts, layout, and what must remain unchanged. For charts, describe changes in bars or lines without invented numbers. A **single scene defaults to two 5-second renders**, so six scenes produce about one minute after trimming. The two-scene example produces about 20 seconds. More scenes and frames mean more image calls and GPU time.

Validate without spending credits:

```powershell
python bench/h3_three_frame_pipeline.py validate --manifest bench/examples/h3_three_frame_example.json
```

## 2. Generate and review frames on your local machine

Install the image-stage dependencies in your Python environment:

```powershell
python -m pip install openai python-dotenv
```

Set `HEYHI_OPENAI_API_KEY` or `OPENAI_API_KEY` in your environment, or put it in the repo-root `.env` (already ignored by Git). The script loads `.env` if `python-dotenv` is installed. Do not paste the key into the storyboard.

Preview the image-call plan first:

```powershell
python bench/h3_three_frame_pipeline.py frames --manifest bench/examples/h3_three_frame_example.json
```

Generate images with an explicit paid-call flag:

```powershell
python bench/h3_three_frame_pipeline.py frames --manifest bench/examples/h3_three_frame_example.json --execute
```

Optional: add `--style-reference path/to/approved_style.png` to guide each **start** frame. The middle and end frames use the scene's previous images for continuity. The default model is `gpt-image-2` at `1536x864`, medium quality. Override with `--image-model`, `--image-size`, or `--image-quality` as needed. [OpenAI's image API guide](https://developers.openai.com/api/docs/guides/image-generation) documents these settings.

Create and open the gallery:

```powershell
python bench/h3_three_frame_pipeline.py review --manifest bench/examples/h3_three_frame_example.json
Start-Process _storage/h3_three_frame_runs/h3_three_frame_example/review.html
```

Generated images are kept on reruns. To fix a frame, replace its PNG manually in the `images/` directory. To regenerate a middle frame, delete its middle **and end** PNGs, then rerun `frames --scene scene01 --execute`. To regenerate a start frame, delete all three PNGs for that scene first. This prevents a later frame from silently referring to an obsolete earlier frame.

## Optional: style sheet and parallel frames

Scenes are independent, so to give them one shared look without chaining them, add a `sheet` section to the storyboard (see [`bench/examples/h3_sheet_example.json`](../bench/examples/h3_sheet_example.json)): a `palette` text plus lists of `characters`, `props` and `backgrounds`.

1. `sheet --execute` generates one reference page, `images/style_sheet.png` (palette swatches, characters, props, no text). Review it in the gallery; to redo it, delete the PNG and rerun.
2. `frames --execute` refuses to run until the sheet exists. Every scene's **start** frame is then an image edit that references the sheet (palette, line weight, characters and props are reused; its layout must not be). Middle and end frames chain from the start as before.
3. Scenes are generated concurrently (`--workers`, default 4); the three frames inside a scene stay sequential. If a scene fails, the other scenes' frames are kept and a rerun resumes.

Dependency graph: `sheet -> every start -> every middle -> every end`, so the wall time is four image calls deep instead of three per scene. `--style-reference` cannot be combined with a sheet. A storyboard without `sheet` behaves exactly as before.

## Optional: start from frames and prompts you already have

You do not have to start at the image stage. Per scene you can supply your own frames and your own video prompts and go straight to `render`:

- `"shape": "pair"` makes a **shot** with only a start and an end frame and one clip (start → end). It needs `"upload": ["start", "end"]` and `"video_prompt_a"`.
- `"upload": ["start", ...]` on a normal scene lists the frames you provide (`start`, `middle`, `end`). The `frames` stage keeps them and only generates the others; a frame you listed but did not place is reported, never generated.
- `"video_prompt_a"` / `"video_prompt_b"` replace the template video prompt and are sent to the model exactly as written. Without them the template is used (it needs `motion_a` / `motion_b`).
- `style` may be empty when every frame and every video prompt is yours.

Frames are plain PNGs in `images/<scene>_<start|middle|end>.png`; the web UI converts any image you upload into that file. A minimal storyboard:

```json
{"scenes": [{"id": "shot01", "shape": "pair", "upload": ["start", "end"],
             "video_prompt_a": "The mascot walks to the right while the lightbulb lights up."}]}
```

In the UI (step 1) use "+ Add shot from my own start and end frames", save, upload the two images in step 2, then render in step 3. To try a different prompt, edit it, choose "Update project", and render with "replace existing clips" ticked.

## 3. Copy approved frames and scripts to the GPU server

The example below uses the existing MiniMax server. Adjust the SSH host and server paths for your own installation. Run these PowerShell commands from the repository root:

```powershell
$run = "_storage/h3_three_frame_runs/h3_three_frame_example"
$hostName = "dave@100.104.69.66"
$project = "/home/dave/projects/minimax-h3"
ssh $hostName "mkdir -p $project/bench $project/inputs/three_frame_demo"
scp bench/h3_three_frame_pipeline.py bench/run_h3_bf16.py bench/examples/h3_three_frame_example.json "${hostName}:$project/bench/"
scp -r "$run/images" "${hostName}:$project/inputs/three_frame_demo/"
```

On that server the default FL2VA model is `/srv/models/minimax/gguf/minimax_h3_fl2va_pruned-Q4_K.gguf`, and the default turbo LoRA is `/srv/models/minimax/turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors`. The runner expects its existing `sd-cli`, VAEs and text encoder under the paths in `bench/run_h3_bf16.py`. Two 48 GB GPUs are used as separate devices; their memory is not pooled into a single 96 GB device.

## 4a. Render through the FL2VA sd-server (recommended)

If an FL2VA `sd-server` is already running (for example port 8002), `render` sends each half-scene to it over HTTP through the Atlas H3 client, with the start frame as `init_image` and the end frame as `end_image`. No `sd-cli` or model paths are needed. Set `MINIMAX_H3_FL2VA_URL` in `.env` (or pass `--server-url`), then:

```
python bench/h3_three_frame_pipeline.py render --manifest bench/examples/h3_three_frame_example.json --execute
```

Server renders default to 768P and 12 steps (`DEFAULT_RESOLUTION` and `DEFAULT_STEPS` at the top of `bench/h3_three_frame_pipeline.py`; override with `--resolution` and `--steps`, or in the UI's Render step, which shows these values); pass `--steps 4` only if the server loads the turbo LoRA. The web UI at `/frame-slice/` uses this path. The local `sd-cli` route below is used only when no server URL is configured.

## 4b. Render with the local sd-cli (GPU box only)

Preview the commands first:

```powershell
ssh $hostName "cd $project && .venv/bin/python bench/h3_three_frame_pipeline.py render --manifest bench/h3_three_frame_example.json --output-dir inputs/three_frame_demo"
```

Render **one scene** as a quality check:

```powershell
ssh $hostName "cd $project && .venv/bin/python bench/h3_three_frame_pipeline.py render --manifest bench/h3_three_frame_example.json --output-dir inputs/three_frame_demo --scene scene01 --execute"
```

Copy those two WebM clips back and inspect their first, middle and last frames before spending GPU time on the rest. When satisfied, run all scenes; completed clips are skipped:

```powershell
ssh $hostName "cd $project && .venv/bin/python bench/h3_three_frame_pipeline.py render --manifest bench/h3_three_frame_example.json --output-dir inputs/three_frame_demo --execute"
scp -r "${hostName}:$project/inputs/three_frame_demo/clips" "$run/"
```

For a different GPU placement, use `--backend` and `--max-vram`. The defaults mirror the working FL2VA Q4 setup from the earlier case 1 render. `--seconds` defaults to 5 per half-scene and `--steps` to 4. GPU calls only happen with `--execute`. If a rendered clip looks wrong, remove **only that WebM** on the server and rerun the same scene. Keep the approved PNGs.

## 4c. Sound effects (optional, on the GPU box)

H3's own sound never reaches the final video: the `voice` stage converts it to speech only (noise removal on), and `assemble` joins video only. So effects are a separate track, made from text with Stable Audio Open on the GPU.

**The effects are decided after the clips are rendered, from the clips, and the timing is measured.** Nothing is written in advance, and no model guesses a time. Run the `sfx` stage once the clips exist (the UI's **Sound effects** panel appears under step 4 when they do).

1. **Measure.** `app/clients/sfx_motion.py` reads each rendered clip at 12 frames a second and compares neighbouring frames. A run of frames that changed is one *movement*, with a start (the first frame in which the change shows), a length, a strength (the most of the picture that changed in one step) and the area it covers. A lip-sized flicker is below the threshold. This finds every movement (a presenter's hands, a camera drift and a slide element appearing all change pixels) and costs nothing. To see what it finds on a clip: `python -m app.clients.sfx_motion clip.webm`.
2. **Look.** The OpenAI vision model (`ATLAS_SFX_CLIP_MODEL`, else `ATLAS_FRAME_SLICE_LLM`, else `gpt-5.5`; key `HEYHI_OPENAI_API_KEY`; one call per clip) is shown three whole frames and, for each movement, the changed area before, during and after it plus the whole picture. For each it says what moves (size, material, direction, speed) and then either no sound (a person talking or gesturing, a camera drift, a shimmer) or what that movement would sound like, with the same shape in time; plus one **ambience** for the place. It never gives a time: each sound is placed at the **start of its measured movement** and lasts as long as it (plus a short tail, 0.4 to 2 s). The prompt has no list of sounds to choose from, only principles (size sets weight and pitch, speed sets how sudden, material sets texture), and it is told not to reuse a sound for a different motion. It is also told the video's look and style, the kind of shot, what the script meant to show (only as a hint) and the line spoken over the clip. The decision, and the measured movements it was based on, are saved in `sfx/<scene>_<half>.plan.json`, so a clip is watched once. A slide with no movement is silent without any call.
3. **Make.** Each sound is made by Stable Audio Open (an ambience as long as the clip, a one-off 2 s then cut to the movement's length), then mixed into `sfx/<scene>_<half>.wav`, exactly `--clip-seconds` long: the ambience under the whole clip at half level, each one-off starting where its sound begins (found by listening for the take's onset) at its movement's start. Existing files are kept; one batch, one model load.

| It looks at | What changes |
| --- | --- |
| `look: illustrated` | Cartoon sound design: light, stylised, a little exaggerated. Never realistic foley. |
| `look: realistic` | Natural recorded foley and room sound: real materials in real spaces. Cartoon sounds are dropped. |
| `look: slides` | A clean motion-graphics sound designed for each element that moves (a panel sliding in, a bar growing, a line drawn, text fading in), from what it is and how it moves. Never the presenter. No ambience. |
| the style and subject | A serious subject (security, safety, health, money, compliance) gets restrained, low sounds, even in a cartoon look. |
| each shot's `kind` | `speaking`: only quiet room tone or small physical sounds, never anything that competes with speech. `action`: the sounds of what happens, landing with it. `visual`: the sound of the thing shown. |

**Only what can be trusted is kept.** A sound is dropped, with its reason saved in the plan and shown in the UI, when the model says that movement has no sound, has low confidence, the movement starts within 0.5 s of the clip's end (a movement that starts before 0.3 s is kept, with its sound placed at 0.3 s), the description is speech or music (the sound model would put them in) or, in a photographic video, a cartoon sound, it sits within 0.4 s of another, or it is a seventh in one clip. **A clip with nothing trusted stays silent**: no sound beats a wrong one. Not measured yet on real clips: how well the thresholds separate slide animation from presenter motion, and how the sounds come out, so check `python -m app.clients.sfx_motion` and the plans (`sfx/*.plan.json`, whose `events` list is the measurement) on a first run. To decide a clip again, use *Watch and make every effect again* (or delete its plan and effects file).

```bash
python bench/h3_three_frame_pipeline.py sfx --manifest <manifest> --output-dir <run> --execute
```

Without `--execute` it only lists what will be watched, or what was decided. It needs the clips rendered first and fails before any paid call when one is missing. A second GPU is not needed: pin one with `CUDA_VISIBLE_DEVICES`. Measured on an RTX PRO 5000: about 2 s for a 5 s sound at the default 50 steps (`--sfx-steps`); 100 steps sounded the same. You can add sound to a project that is already rendered without rendering anything again: run `sfx`, then `assemble` with *replace* (assemble refuses to overwrite an existing `final/video.mp4` otherwise).

The model needs torch and diffusers, which the Atlas environment does not have, so the stage runs it in a worker process:

| Environment variable | Meaning |
| --- | --- |
| `STABLE_AUDIO_OPEN_DIR` | the model folder in diffusers layout, default `/srv/models/stable-audio-open` |
| `STABLE_AUDIO_OPEN_PYTHON` | a Python with torch, diffusers, transformers 4.46.3, diffusers 0.32.2 and soundfile, default the app's own Python |

The model is gated: accept its licence on Hugging Face (`stabilityai/stable-audio-open-1.0`) and `hf download` it. It is under the Stability AI Community License, free below US$1M yearly revenue. The server process must be in the group that owns the model folder (`sharedfolder` on the box): a process started before the user was added to the group cannot read it, and the UI's button stays disabled (`capabilities.sfx_model` false).

**In the cut.** `assemble --sfx-volume 0.2` (the default; 0.35 was too loud) (the UI has a field) places each half's effects file at its clip's start, under the speech. While anyone speaks the effects are pushed down by a compressor keyed on the speech, then come back up. The effects need no speech to exist: music may ride on effects alone.

## 5. Assemble locally

Install FFmpeg so `ffmpeg` is available in the terminal. Preview assembly:

```powershell
python bench/h3_three_frame_pipeline.py assemble --manifest bench/examples/h3_three_frame_example.json
```

Write `_storage/h3_three_frame_runs/h3_three_frame_example/final/video.mp4`:

```powershell
python bench/h3_three_frame_pipeline.py assemble --manifest bench/examples/h3_three_frame_example.json --execute
```

To add an existing full-length narration and background music in postproduction:

```powershell
python bench/h3_three_frame_pipeline.py assemble --manifest bench/examples/h3_three_frame_example.json --voice path/to/narration.mp3 --music path/to/music.mp3 --music-volume 0.10 --execute
```

The assembly step drops MiniMax-generated audio and uses the supplied narration (and the sound effects, if made). It trims each half-scene to `--clip-seconds 5` by default and makes simple cuts at the shared middle frame. If the narration or music changes after an assembly, move the existing `final/video.mp4` aside before rerunning; the script protects an existing final file. The video model never renders readable text; subtitles are burned in afterwards (below). Add exact titles in a later edit, as in the case 1 demo.

**Subtitles.** `assemble --subtitles boxed` (the default; `ass`, `libass`, `drawtext`, `auto` or `none` also work; the UI has a select) burns every spoken line in with the same renderer the studio and the PDF review flow use (`app/pipeline/renderer.py`): the same rounded box, wrapping, minimum caption length, merging of cues that are too close, and font choice for the project's `language`. There is one caption per spoken half: that half's `line_a` / `line_b`, shown from where its first word starts to where its last word ends in the audio laid over it (the narrator's take or the character's converted voice, measured on the file). A half with no line or no audio gets none. Unlike the studio there are no per-phrase timings, so a line with two sentences is one caption. `final/subs.srt` is kept, and so is `final/video_no_subtitles.mp4`, the cut before the captions went on.

## Practical checks

- Review all start, middle and end images at full size; the action must be visible between each pair.
- Inspect several frames **inside each WebM**, especially charts, hands and character faces. Good keyframes alone do not prove smooth or faithful motion.
- Keep every approved image at the same 16:9 resolution. Regenerate or crop mismatched images before rendering.
- Verify the final video with `ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1 final/video.mp4` and play it with audio.
- Use a fresh output directory for a new branch or experiment so prior benchmarks are preserved.
