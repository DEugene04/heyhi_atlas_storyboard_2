#!/usr/bin/env bash
set -euo pipefail

# Usage: bash remote_h3_case1_v2.sh <0|1> [first-scene] [last-scene] [shot]
lane=${1:?GPU lane 0 or 1}
[[ "$lane" == 0 || "$lane" == 1 ]] || exit 2
first_scene=${2:-1}
last_scene=${3:-5}
shot_arg=${4:-all}

cd /home/daffa/projects/minimax-h3
base=inputs/case1_substyles/minimal_v2
out=outputs/case1_substyles_fl2va/minimal_v2
mkdir -p "$out"
model=/srv/models/minimax/gguf/minimax_h3_fl2va_pruned-Q4_K.gguf
lora=/srv/models/minimax/turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
backend='diffusion=cuda0,te=cuda1,vae=cuda0'
[[ "$lane" == 1 ]] && backend='diffusion=cuda1,te=cuda0,vae=cuda1'

for scene in $(seq "$first_scene" "$last_scene"); do
  for shot in 1 2 3; do
    [[ "$shot_arg" == all || "$shot_arg" == "$shot" ]] || continue
    name="scene${scene}_shot${shot}"
    video="$out/${name}.webm"
    [[ -s "$video" ]] && { echo "Skipping $name"; continue; }
    echo "Rendering $name on GPU lane $lane"
    .venv/bin/python run_h3_bf16.py --mode fl2va \
      --diffusion-model "$model" \
      --first-frame "$base/images/${name}_start.png" \
      --last-frame "$base/images/${name}_end.png" \
      --prompt-file "$base/prompts/${name}_fl2va.txt" \
      --seconds 5 --steps 4 --seed "$((900 + scene*20 + shot))" --lora "$lora" \
      --backend "$backend" --max-vram cuda0=43,cuda1=39 \
      --output "$video" --run > "$out/${name}.log" 2>&1
  done
done
