#!/usr/bin/env bash
set -euo pipefail

cd /home/daffa/projects/minimax-h3
for variant in matched alternate; do
  for case_id in case3 case1 case2; do
    echo "Starting $variant $case_id at $(date -Is)"
    bash remote_h3_bf16_six_videos.sh "$variant" "$case_id"
    echo "Completed $variant $case_id at $(date -Is)"
  done
done
echo "All six BF16 videos rendered at $(date -Is)"
