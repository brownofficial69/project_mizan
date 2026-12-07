#!/bin/bash
# Phase 1b sweep (PREREG_5.md). One heavy-run job per (eps, method, pressure), niced,
# so render jobs can take the heavy-run lock between them. Re-running skips finished jobs.
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${MIZAN_PY:-/home/shaed/comfy/.venv/bin/python}"
cd "$REPO"
E18=1.8049506279058662
jobs=(
  "4.0 penalty 1000 check"
  "4.0 penalty 10000"  "4.0 barrier 10000"
  "4.0 penalty 100000" "4.0 barrier 100000"
)
for w in 10 100 1000; do jobs+=("$E18 scaled_penalty $w"); done
for w in 1 10 100 1000; do jobs+=("$E18 auglag $w"); done
for w in 10 100 1000 10000 100000; do jobs+=("4.0 scaled_penalty $w"); done
for w in 1 10 100 1000 10000 100000; do jobs+=("4.0 auglag $w"); done

gpu_free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
for pass in 1 2 3; do
for j in "${jobs[@]}"; do
  read -r eps method w tag <<<"$j"
  dir="experiments/phase1/results/baselines/eps$( [ "$eps" = 4.0 ] && echo 4 || echo 1.8 )"
  [ "$tag" = check ] && dir="experiments/phase1/results/baselines/check"
  [ -f "$dir/${method}_w${w}.json" ] && { echo "skip $eps $method $w"; continue; }
  mkdir -p "$dir"
  # wait (without holding the heavy-run lock) until the GPU has room; never compete with renders/LLMs
  while [ "$(gpu_free_mb)" -lt 1400 ]; do sleep 60; done
  echo "=== $(date +%T) eps=$eps $method w=$w"
  heavy-run env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH="$REPO" HF_HUB_OFFLINE=1 nice -n 19 ionice -c 3 \
    "$PY" experiments/phase1/baselines.py --eps "$eps" --method "$method" --pressure "$w" --device cuda --out "$dir" \
    >>"$dir/${method}_w${w}.log" 2>&1
  tail -1 "$dir/${method}_w${w}.log"
done
done
echo "=== $(date +%T) all done"
