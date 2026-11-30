#!/usr/bin/env bash
set -euo pipefail

queue_pid=${1:?running queue PID}
cd /home/daffa/projects/minimax-h3
log=outputs/bf16_six_videos/queue.log
until grep -Fq "All six BF16 videos rendered" "$log"; do
  kill -0 "$queue_pid" 2>/dev/null || {
    echo "Main queue stopped before completion" >&2
    exit 1
  }
  sleep 15
done
bash remote_h3_bf16_case1_repair.sh
