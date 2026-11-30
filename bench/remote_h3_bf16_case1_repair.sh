#!/usr/bin/env bash
set -euo pipefail

cd /home/daffa/projects/minimax-h3
out=outputs/bf16_six_videos/repair_case1_scene5
refs=inputs/bf16_six_videos/repair_case1_scene5
image=inputs/full_h3_audio/case1_scene5.png
lora=/srv/models/minimax/turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors
mkdir -p "$out"
for shot in 1 2 3; do
  output="$out/shot${shot}.webm"
  [[ -s "$output" ]] && continue
  echo "Rendering case 1 scene 5 repair shot $shot"
  .venv/bin/python run_h3_bf16.py --mode ref2va \
    --image "$image" --audio "$refs/shot${shot}_voice.wav" \
    --prompt-file "$refs/shot${shot}.txt" \
    --seconds 5 --steps 4 --seed "$((247 + shot))" --lora "$lora" \
    --backend 'diffusion=cuda0&cuda1,te=cuda1,vae=cuda0' \
    --split-mode row --max-vram cuda0=43,cuda1=39 \
    --output "$output" --run > "$out/shot${shot}.log" 2>&1
done
echo "Case 1 repair shots complete"
