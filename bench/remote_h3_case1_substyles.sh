#!/usr/bin/env bash
set -euo pipefail

# Usage: bash remote_h3_case1_substyles.sh <minimal|mascot> [scene [shot]]
style=${1:?minimal or mascot}
[[ "$style" == minimal || "$style" == mascot ]] || exit 2
scene_arg=${2:-all}
shot_arg=${3:-all}

cd /home/daffa/projects/minimax-h3
base=inputs/case1_substyles/$style
out=outputs/case1_substyles_fl2va/$style
mkdir -p "$out" "$base/voice_refs"
lora=/srv/models/minimax/turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
model=/srv/models/minimax/gguf/minimax_h3_fl2va_pruned-Q4_K.gguf
backend='diffusion=cuda0,te=cuda1,vae=cuda0'
[[ "$style" == mascot ]] && backend='diffusion=cuda1,te=cuda0,vae=cuda1'

for scene in 1 2 3 4 5; do
  [[ "$scene_arg" == all || "$scene_arg" == "$scene" ]] || continue
  for shot in 1 2 3; do
    [[ "$shot_arg" == all || "$shot_arg" == "$shot" ]] || continue
    video="$out/scene${scene}_shot${shot}.webm"
    [[ -s "$video" ]] && { echo "Skipping $video"; continue; }
    echo "Rendering $style scene $scene shot $shot"
    .venv/bin/python run_h3_bf16.py --mode fl2va \
      --diffusion-model "$model" \
      --first-frame "$base/images/scene${scene}_shot${shot}_start.png" \
      --last-frame "$base/images/scene${scene}_shot${shot}_end.png" \
      --prompt-file "$base/prompts/scene${scene}_shot${shot}_fl2va.txt" \
      --seconds 5 --steps 4 --seed "$((410 + scene*20 + shot))" --lora "$lora" \
      --backend "$backend" \
      --max-vram cuda0=43,cuda1=39 \
      --output "$video" --run > "$out/scene${scene}_shot${shot}.log" 2>&1
  done
done
