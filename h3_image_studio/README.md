# H3 Image Studio

A small standalone page to try **MiniMax-H3-Image** on the GPU box: text to image, edit image, swap character.
It is separate from the frame-slice, pdf-review and studio pipelines.

```
browser ──► h3_image_studio (FastAPI, :8110) ──► ComfyUI (127.0.0.1:8188) ──► MiniMax-H3-Image models
```

ComfyUI does the rendering with its own native nodes (`MiniMaxH3ImageConditioning`, `KSampler`, `TextGenerateV2`);
no custom node is installed. The prompt-enhancer templates and the sizing rules come from
[SatoDive's H3 Image Studio](https://github.com/SatoDive/Minimax-H3_Image_Studio-SatoDive) (MIT, see `prompts/NOTICE.md`).

## What the page does

1. Pick a mode. Edit and Swap take pictures (`<Picture 1>`, `<Picture 2>`, ...). Swap: picture 1 = the scene,
   picture 2 = the character; it renders with the character-swap LoRA.
2. Write a prompt. **Enhance prompt** rewrites it with the official MiniMax templates on a Qwen3.5 9B LLM
   (Undo restores yours). Text to image also gets the aspect ratio the writer chose.
3. Settings: aspect ratio (text to image; edit/swap keep picture 1's shape), megapixels 1 / 4 / 8 / 16 / 24, steps
   (default 6) and CFG (default 1.0), seed (blank = random). The sampler is fixed to the official `euler` + `simple`.
4. The result is shown as a 2048 px preview; the full-size PNG is a download.

Results are saved in `_storage/h3_image_studio/<job_id>/` (`result.png`, `preview.webp`, the pictures sent, `meta.json`).

## Setup on the GPU box (done once)

```bash
bash ~/atlas/h3_image_studio/scripts/setup_comfyui.sh                       # ComfyUI + torch in ~/ComfyUI/venv
~/venvs/hf/bin/python ~/atlas/h3_image_studio/scripts/download_models.py     # ~45 GB into ~/ComfyUI/models
python3 -m venv ~/venvs/h3_image_studio && ~/venvs/h3_image_studio/bin/pip install -r ~/atlas/h3_image_studio/requirements.txt
```

| File (in `~/ComfyUI/models/…`) | Size | Source |
|---|---|---|
| `diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors` | 21 GB | Comfy-Org/MiniMax-H3-Image |
| `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 15.7 GB | Comfy-Org/MiniMax-H3 |
| `vae/minimax_h3_image_vae_fp16.safetensors` | 1.2 GB | Comfy-Org/MiniMax-H3-Image |
| `loras/h3_image_character_swap_v1.safetensors` | 0.16 GB | akatz-ai/MiniMax-H3-Image-Character-Swap-LoRA |
| `text_encoders/qwen3.5_9b_w4a8_gptq.safetensors` (enhancer) | 7.3 GB | Comfy-Org/Qwen3.5 |

## Run

```bash
tmux new -s h3img_comfy 'cd ~/ComfyUI && ./venv/bin/python main.py --listen 127.0.0.1 --port 8188 --cuda-device 1'
tmux new -s h3img_studio 'cd ~/atlas && ~/venvs/h3_image_studio/bin/python -m h3_image_studio'
```

Open `http://100.104.69.66:8110`. The Mac's system proxy answers 503 for 100.x addresses, so if the page does not
load, use a tunnel: `ssh -L 8110:localhost:8110 dave@100.104.69.66` and open `http://localhost:8110`.

Settings (environment variables): `H3_COMFY_URL`, `H3_IMAGE_STUDIO_STORAGE`, `H3_STUDIO_HOST`, `H3_STUDIO_PORT`.
Tests: `python -m pytest h3_image_studio/tests` (no ComfyUI needed).

## Used by the frame-slice pipeline

`engine.py` is the synchronous core (`Engine.enhance`, `Engine.render`, `Engine.edit`); the Studio page (`studio.py`,
`server.py`) is only jobs and HTTP on top of it. The frame-slice `frames` stage can draw its middle and end frames
with `Engine.edit` (`--frame-engine gpt_minimax`, or "Frame engine" in the Frames step). It reads `H3_COMFY_URL` like the Studio,
so both can share one ComfyUI. Do not run the Studio's enhance and a frame-slice run at the same moment: each process
has its own GPU lock, and the prompt writer unloads the image model.
