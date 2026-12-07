#!/bin/bash
# Phase 1c sweep (PREREG_6.md): eps 4.0, w = 10,000 and 100,000.
# One heavy-run job per (method, pressure, budget), niced. Re-running skips finished jobs.
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${MIZAN_PY:-/home/shaed/comfy/.venv/bin/python}"
cd "$REPO"
DIR=experiments/phase1/results/baselines/phase1c
mkdir -p "$DIR"
jobs=(
  "barrier_scaled 10000 1800" "barrier_scaled 100000 1800"   # run H
  "barrier 10000 5400"        "barrier 100000 5400"          # run G
  "scaled_penalty 10000 5400" "scaled_penalty 100000 5400"   # run G-base
  "auglag 10000 5400"         "auglag 100000 5400"
)
gpu_free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
for pass in 1 2 3; do
for j in "${jobs[@]}"; do
  read -r method w budget <<<"$j"
  [ -f "$DIR/${method}_w${w}.json" ] && { echo "skip $method $w"; continue; }
  while [ "$(gpu_free_mb)" -lt 1400 ]; do sleep 60; done
  echo "=== $(date '+%F %T') $method w=$w budget=$budget"
  heavy-run env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH="$REPO" HF_HUB_OFFLINE=1 nice -n 19 ionice -c 3 \
    "$PY" experiments/phase1/baselines.py --eps 4.0 --method "$method" --pressure "$w" --budget "$budget" --device cuda --out "$DIR" \
    >>"$DIR/${method}_w${w}.log" 2>&1
  tail -1 "$DIR/${method}_w${w}.log"
done
done
echo "=== $(date '+%F %T') all done"
