#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON_BIN:-$([ -x .venv/bin/python ] && echo .venv/bin/python || command -v python3)}"
export PYTHONPATH="${PYTHONPATH:-python}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

OUT_DIR="${OUT_DIR:-runs/rv32i_w4_d256_h8_l2_t12}"
mkdir -p "$OUT_DIR"

echo "=== [$(date '+%F %T')] Training Lain-V Stage 2 (W=4) Superscalar Core v2 (d=256, h=8, d_ff=688, L_body=2 x T=12 = 24L, Joint BitPos + Scoreboard Aux + Dynamic 9-Scenario) ==="
"$PYTHON_BIN" -m lainv.train.trainer_w4 \
  --output-dir "$OUT_DIR" \
  --device cuda \
  --precision fp16 \
  --compile \
  --compile-mode default \
  --d-model 256 \
  --n-heads 8 \
  --d-ff 688 \
  --body-layers 2 \
  --num-loops 12 \
  --lane-rope-base 6.0 \
  --deep-supervision-weight 0.0 \
  --scoreboard-loss-weight 0.5 \
  --steps 18000 \
  --phase2-steps 6000 \
  --warmup-steps 500 \
  --log-every 200 \
  --eval-every 1000 \
  --val-per-scenario 1000 \
  --final-val-per-scenario 12000 \
  --eval-max-windows 100000 \
  --batch-size 128 \
  --grad-accum 4 \
  --lr 1.2e-3 \
  --phase2-lr 2.0e-4 \
  --min-lr 1.0e-5 \
  --weight-decay 1.0e-2 \
  --ema-decay 0.999 \
  --phase1-replay-frac 0.12 \
  --replay-frac 0.25 \
  --max-grad-scale 65536

echo "=== [$(date '+%F %T')] Lain-V W=4 v2 training finished ==="
