#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON_BIN:-$([ -x .venv/bin/python ] && echo .venv/bin/python || command -v python3)}"
export PYTHONPATH="${PYTHONPATH:-python}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

INIT_CKPT="${INIT_CKPT:-runs/rv32i_w4_d256_h8_l2_t12_hamming8k/last.pt}"
OUT_DIR="${OUT_DIR:-runs/rv32i_w4_d256_h8_l2_t12_brnofwd4k}"
mkdir -p "$OUT_DIR"

echo "=== [$(date '+%F %T')] Non-Forwarded L3 Branch & Zero-Reg Branch Polish from $INIT_CKPT -> $OUT_DIR (4k steps: 2k P1 + 2k P2) ==="
"$PYTHON_BIN" -m lainv.train.trainer_w4 \
  --init-from "$INIT_CKPT" \
  --output-dir "$OUT_DIR" \
  --device cuda \
  --precision fp16 \
  --compile \
  --compile-mode default \
  --seed 20261228 \
  --d-model 256 \
  --n-heads 8 \
  --d-ff 688 \
  --body-layers 2 \
  --num-loops 12 \
  --lane-rope-base 6.0 \
  --deep-supervision-weight 0.0 \
  --scoreboard-loss-weight 0.5 \
  --steps 2000 \
  --phase2-steps 2000 \
  --warmup-steps 100 \
  --log-every 200 \
  --eval-every 500 \
  --val-per-scenario 1000 \
  --final-val-per-scenario 12000 \
  --eval-max-windows 100000 \
  --batch-size 128 \
  --grad-accum 4 \
  --lr 8.0e-5 \
  --phase2-lr 1.5e-5 \
  --min-lr 2.0e-6 \
  --weight-decay 1.0e-2 \
  --ema-decay 0.999 \
  --phase1-replay-frac 0.15 \
  --replay-frac 0.30 \
  --near-miss-margin 2.5 \
  --max-grad-scale 65536 \
  --eval-elfs \
    examples/build/hello.elf \
    examples/build/isa_torture.elf \
    examples/build/quicksort.elf \
    examples/build/sieve.elf \
    examples/build/fib.elf \
    examples/oi/build/rv32i/p8819_galaxy.elf \
    examples/oi/build/rv32i/p4779_dijkstra.elf \
    examples/oi/build/rv32i/p7075_julian.elf \
    examples/oi/build/rv32i/p1601_p3374_combo.elf \
    examples/oi/build/rv32i/p18118_bomb.elf \
  --final-elfs \
    examples/oi/build/rv32i/p1219_nqueens.elf

echo "=== [$(date '+%F %T')] Lain-V W=4 brnofwd4k finished ==="
