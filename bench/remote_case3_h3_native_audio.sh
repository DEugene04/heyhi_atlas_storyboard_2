#!/usr/bin/env bash
set -euo pipefail

cd /home/daffa/projects/minimax-h3
mkdir -p outputs/case3_presenter/native_audio
for i in $(seq -w 1 12); do
  output="outputs/case3_presenter/native_audio/shot${i}.webm"
  if [[ -s "$output" ]]; then
    echo "Skipping completed shot ${i}"
    continue
  fi
  echo "Rendering dialogue shot ${i}"
  audio_reference="inputs/case3_presenter/voice_refs/shot${i}.wav"
  # Shot 10's own five-second reference starts mid-phrase; a clean start from
  # the same ElevenLabs voice gives the model a clearer timbre example.
  if [[ "$i" == "10" ]]; then
    audio_reference="inputs/case3_presenter/voice_refs/shot01.wav"
  fi
  .venv/bin/python run_h3.py \
    --mode ref2va \
    --image inputs/full_h3_audio/green_start_frame.png \
    --audio "$audio_reference" \
    --prompt-file "inputs/case3_presenter/native_audio_prompts/shot${i}.txt" \
    --seconds 5 --steps 4 \
    --lora /srv/models/minimax/turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors \
    --output "$output" --run \
    > "outputs/case3_presenter/native_audio/shot${i}.log" 2>&1
  echo "Completed dialogue shot ${i}"
done
