#!/usr/bin/env bash
set -euo pipefail

cd /home/daffa/projects/minimax-h3
mkdir -p outputs/short_scene_fix
for case in case1 case2; do
  scene=2
  for shot in 1 2 3; do
    name="${case}_scene${scene}_shot${shot}"
    output="outputs/short_scene_fix/${name}.webm"
    if [[ -s "$output" ]]; then
      echo "Skipping completed ${name}"
      continue
    fi
    echo "Rendering ${name}"
    .venv/bin/python run_h3.py \
      --mode ref2va \
      --image "inputs/full_h3_audio/${case}_scene${scene}.png" \
      --audio "inputs/short_scene_fix/${name}_voice.wav" \
      --prompt-file "inputs/short_scene_fix/${name}.txt" \
      --seconds 5 --steps 4 \
      --lora /srv/models/minimax/turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors \
      --output "$output" --run \
      > "outputs/short_scene_fix/${name}.log" 2>&1
    echo "Completed ${name}"
  done
done
