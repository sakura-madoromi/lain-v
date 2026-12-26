#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON_BIN:-$([ -x .venv/bin/python ] && echo .venv/bin/python || command -v python3)}"
export PYTHONPATH="${PYTHONPATH:-python}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

OUT_DIR="${OUT_DIR:-runs/rv32m_mdu_rad4_d128_h4_l2_t8}"
mkdir -p "$OUT_DIR"

echo "=== [$(date '+%F %T')] Training Lain-V Radix-4 Neural MDU -> $OUT_DIR (16k steps: 12k P1 + 4k P2) ==="
"$PYTHON_BIN" -m lainv.train.trainer_mdu \
  --output-dir "$OUT_DIR" \
  --device cuda \
  --precision fp16 \
  --compile \
  --compile-mode default \
  --seed 20261229 \
  --d-model 128 \
  --n-heads 4 \
  --d-ff 352 \
  --body-layers 2 \
  --num-loops 8 \
  --rope-base 128.0 \
  --mid-loss-weight 0.35 \
  --steps 12000 \
  --phase2-steps 4000 \
  --warmup-steps 400 \
  --log-every 250 \
  --eval-every 1000 \
  --val-per-op 1000 \
  --closed-loop-eval-count 8000 \
  --final-val-per-op 10000 \
  --final-closed-loop-count 100000 \
  --batch-size 512 \
  --grad-accum 1 \
  --lr 2.0e-3 \
  --phase2-lr 3.0e-4 \
  --min-lr 1.0e-5 \
  --weight-decay 1.0e-2 \
  --ema-decay 0.999 \
  --replay-capacity 16384 \
  --phase1-replay-frac 0.15 \
  --replay-frac 0.30 \
  --near-miss-margin 3.0 \
  --max-grad-scale 65536

echo "=== [$(date '+%F %T')] Lain-V Radix-4 Neural MDU training finished ==="
