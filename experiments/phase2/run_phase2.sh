#!/bin/bash
# Phase 2 sweep (experiments/phase1/PREREG_7.md + Amendment 1): 2 learning rates x 6 cells x 5 seeds,
# five methods per job (300 runs).
# One heavy-run job per (cell, eps, seed), niced. Re-running skips finished runs.
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${MIZAN_PY:-/home/shaed/comfy/.venv/bin/python}"
cd "$REPO"
BASE=experiments/phase2/results/runs
E18=1.8049506279058662
gpu_free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
for pass in 1 2; do
for LR in 0.001 0.0001; do
  DIR="$BASE/lr$LR"; mkdir -p "$DIR"
for cell in A B6 B2; do for eps in $E18 4.0; do for seed in 0 1 2 3 4; do
  n=$(ls "$DIR"/${cell}_eps$( [ "$eps" = 4.0 ] && echo 4 || echo 1.80495 )_seed${seed}_*.json 2>/dev/null | wc -l)
  [ "$n" -ge 5 ] && { echo "skip $LR $cell $eps $seed"; continue; }
  while [ "$(gpu_free_mb)" -lt 2500 ]; do sleep 60; done
  echo "=== $(date '+%F %T') lr=$LR cell=$cell eps=$eps seed=$seed"
  heavy-run env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH="$REPO" HF_HUB_OFFLINE=1 nice -n 19 ionice -c 3 \
    "$PY" experiments/phase2/lora_noisy.py --mode run --cell "$cell" --eps "$eps" --seed "$seed" --steps 1000 --lr "$LR" \
    --device cuda --out "$DIR" 2>&1 | grep -E "^(A|B6|B2) |^skip|Error|Traceback"
done; done; done
done
done
echo "=== $(date '+%F %T') all done"
