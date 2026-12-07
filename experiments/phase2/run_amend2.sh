#!/bin/bash
# PREREG_7 Amendment 2: re-run the 20 guard-only runs in the exact-limit (A) cells with the fixed
# rejected-step restore. Originals stay in results/runs/; these go to results/runs_amend2/.
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${MIZAN_PY:-/home/shaed/comfy/.venv/bin/python}"
cd "$REPO"
BASE=experiments/phase2/results/runs_amend2
E18=1.8049506279058662
gpu_free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
for pass in 1 2; do
for LR in 0.001 0.0001; do
  DIR="$BASE/lr$LR"; mkdir -p "$DIR"
for eps in $E18 4.0; do for seed in 0 1 2 3 4; do
  f="$DIR/A_eps$( [ "$eps" = 4.0 ] && echo 4 || echo 1.80495 )_seed${seed}_guard_only.json"
  [ -f "$f" ] && { echo "skip $LR A $eps $seed"; continue; }
  while [ "$(gpu_free_mb)" -lt 2500 ]; do sleep 60; done
  echo "=== $(date '+%F %T') lr=$LR cell=A eps=$eps seed=$seed"
  heavy-run env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH="$REPO" HF_HUB_OFFLINE=1 nice -n 19 ionice -c 3 \
    "$PY" experiments/phase2/lora_noisy.py --mode run --cell A --eps "$eps" --seed "$seed" --steps 1000 --lr "$LR" \
    --methods guard_only --device cuda --out "$DIR" 2>&1 | grep -E "^(A|B6|B2) |^skip|Error|Traceback"
done; done
done
done
echo "=== $(date '+%F %T') all done"
