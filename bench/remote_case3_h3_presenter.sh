#!/usr/bin/env bash
set -euo pipefail

cd /home/daffa/projects/minimax-h3
mkdir -p outputs/case3_presenter
for i in $(seq -w 1 12); do
  output="outputs/case3_presenter/shot${i}.webm"
  if [[ -s "$output" ]]; then
    echo "Skipping completed shot ${i}"
    continue
  fi
  echo "Rendering shot ${i}"
  .venv/bin/python run_h3.py \
    --mode ref2va \
    --image inputs/full_h3_audio/green_start_frame.png \
    --audio "inputs/case3_presenter/voice_refs/shot${i}.wav" \
    --prompt-file "inputs/case3_presenter/shot${i}_prompt.txt" \
    --seconds 5 --steps 4 \
    --lora /srv/models/minimax/turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors \
    --output "$output" --run \
    > "outputs/case3_presenter/shot${i}.log" 2>&1
  echo "Completed shot ${i}"
done
