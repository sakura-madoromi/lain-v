#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON_BIN:-$([ -x .venv/bin/python ] && echo .venv/bin/python || command -v python3)}"
export PYTHONPATH="${PYTHONPATH:-python}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

OUT_DIR="${OUT_DIR:-runs/rv32i_w1_d256_h8_t9}"
mkdir -p "$OUT_DIR"

echo "=== [$(date '+%F %T')] Training Lain-V W=1 32-bit Bit-Sliced RV32I Core (d=256, h=8, SwiGLU, QK-Norm, L_enc=0, T=9, torch.compile + bs=1024x1, P1=25k + P2=10k replay) ==="
"$PYTHON_BIN" -m lainv.train.trainer \
  --output-dir "$OUT_DIR" \
  --device cuda \
  --precision fp16 \
  --compile \
  --compile-mode default \
  --d-model 256 \
  --n-heads 8 \
  --d-ff 688 \
  --encoder-layers 0 \
  --num-loops 9 \
  --steps 25000 \
  --phase2-steps 10000 \
  --warmup-steps 600 \
  --log-every 200 \
  --eval-every 1000 \
  --val-per-op 1000 \
  --final-val-per-op 5000 \
  --batch-size 1024 \
  --grad-accum 1 \
  --lr 1.5e-3 \
  --phase2-lr 2.5e-4 \
  --min-lr 1.0e-5 \
  --weight-decay 1.0e-2 \
  --ema-decay 0.999 \
  --replay-frac 0.25 \
  --max-grad-scale 65536

echo "=== [$(date '+%F %T')] Lain-V W=1 training finished ==="
