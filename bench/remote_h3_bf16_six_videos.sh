#!/usr/bin/env bash
set -euo pipefail

# Usage: bash remote_h3_bf16_six_videos.sh <matched|alternate> <case1|case2|case3>
# Each output has its own path. The Q4 benchmark videos are never touched.
variant=${1:?matched or alternate}
case_id=${2:?case1, case2 or case3}
[[ "$variant" == matched || "$variant" == alternate ]] || exit 2
[[ "$case_id" == case1 || "$case_id" == case2 || "$case_id" == case3 ]] || exit 2

cd /home/daffa/projects/minimax-h3
out="outputs/bf16_six_videos/$variant/$case_id"
mkdir -p "$out"
model="models/bf16/minimax_h3_ref2va_pruned_bf16.safetensors"
lora="/srv/models/minimax/turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors"
[[ -s "$model" ]] || { echo "Missing $model" >&2; exit 2; }

if [[ "$case_id" == case3 ]]; then
  for i in $(seq -w 1 12); do
    output="$out/shot${i}.webm"
    [[ -s "$output" ]] && { echo "Skipping $output"; continue; }
    image="inputs/full_h3_audio/green_start_frame.png"
    prompt="inputs/case3_presenter/native_audio_prompts/shot${i}.txt"
    seed=42
    if [[ "$variant" == alternate ]]; then
      image="inputs/bf16_six_videos/alternate_images/case3_presenter_female_green.png"
      prompt="inputs/bf16_six_videos/alternate_prompts/case3_shot${i}.txt"
      seed=157
    fi
    voice="inputs/case3_presenter/voice_refs/shot${i}.wav"
    [[ "$i" == 10 ]] && voice="inputs/case3_presenter/voice_refs/shot01.wav"
    if [[ "$variant" == alternate ]]; then
      voice="inputs/bf16_six_videos/alternate_voice_refs/case3_shot${i}.wav"
    fi
    echo "Rendering $variant $case_id shot $i"
    .venv/bin/python run_h3_bf16.py --mode ref2va \
      --diffusion-model "$model" \
      --image "$image" --audio "$voice" --prompt-file "$prompt" \
      --seconds 5 --steps 4 --seed "$seed" --lora "$lora" \
      --output "$output" --run > "$out/shot${i}.log" 2>&1
  done
else
  for i in $(seq 1 5); do
    if [[ "$i" == 2 ]]; then
      for shot in 1 2 3; do
        output="$out/scene2_shot${shot}.webm"
        [[ -s "$output" ]] && { echo "Skipping $output"; continue; }
        image="inputs/full_h3_audio/${case_id}_scene2.png"
        prompt="inputs/short_scene_fix/${case_id}_scene2_shot${shot}.txt"
        seed=42
        if [[ "$variant" == alternate ]]; then
          image="inputs/bf16_six_videos/alternate_images/${case_id}_scene2.png"
          prompt="inputs/bf16_six_videos/alternate_prompts/${case_id}_scene2_shot${shot}.txt"
          voice="inputs/bf16_six_videos/alternate_voice_refs/${case_id}_scene2_shot${shot}.wav"
          seed=157
        else
          voice="inputs/short_scene_fix/${case_id}_scene2_shot${shot}_voice.wav"
        fi
        echo "Rendering $variant $case_id scene 2 shot $shot"
        .venv/bin/python run_h3_bf16.py --mode ref2va \
          --diffusion-model "$model" --image "$image" \
          --audio "$voice" \
          --prompt-file "$prompt" --seconds 5 --steps 4 --seed "$seed" \
          --lora "$lora" --output "$output" --run \
          > "$out/scene2_shot${shot}.log" 2>&1
      done
      continue
    fi
    output="$out/scene${i}.webm"
    [[ -s "$output" ]] && { echo "Skipping $output"; continue; }
    image="inputs/full_h3_audio/${case_id}_scene${i}.png"
    prompt="inputs/full_h3_audio/${case_id}_scene${i}.txt"
    voice="inputs/full_h3_audio/${case_id}_scene${i}.mp3"
    seed=42
    if [[ "$variant" == alternate ]]; then
      image="inputs/bf16_six_videos/alternate_images/${case_id}_scene${i}.png"
      prompt="inputs/bf16_six_videos/alternate_prompts/${case_id}_scene${i}.txt"
      voice="inputs/bf16_six_videos/alternate_voice/${case_id}_scene${i}.mp3"
      seed=157
    fi
    echo "Rendering $variant $case_id scene $i"
    .venv/bin/python run_h3_bf16.py --mode ref2va \
      --diffusion-model "$model" \
      --image "$image" --audio "$voice" \
      --prompt-file "$prompt" \
      --seconds 12.2 --steps 4 --seed "$seed" --lora "$lora" \
      --output "$output" --run > "$out/scene${i}.log" 2>&1
  done
fi
