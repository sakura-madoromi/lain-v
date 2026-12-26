#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p build/rv32im

if command -v ld.lld >/dev/null 2>&1; then
  LD_BIN="$(command -v ld.lld)"
else
  SYSROOT="$(rustc --print sysroot)"
  LD_BIN="$(find "$SYSROOT" -name ld.lld -type f | head -n 1)"
fi
if [ -z "${LD_BIN:-}" ]; then
  echo "ERROR: could not locate ld.lld" >&2
  exit 1
fi

RV_IM_FLAGS=(--target=riscv32 -march=rv32im -mabi=ilp32 -O2 -ffreestanding -nostdlib -fno-builtin -fno-pic -Wall -Wextra -Werror)

clang "${RV_IM_FLAGS[@]}" -c ../start.S -o build/rv32im/start.o
clang "${RV_IM_FLAGS[@]}" -c ../softmath.c -o build/rv32im/softmath.o

PROGS=(p18118_bomb p8819_galaxy p4779_dijkstra p7075_julian p1601_p3374_combo p1219_nqueens mdu_torture)

for prog in "${PROGS[@]}"; do
  clang "${RV_IM_FLAGS[@]}" -c "${prog}.c" -o "build/rv32im/${prog}.o"
  "$LD_BIN" -T ../link.ld -nostdlib --gc-sections -o "build/rv32im/${prog}.elf" \
    build/rv32im/start.o build/rv32im/softmath.o "build/rv32im/${prog}.o"
  echo "Built RV32IM ELF: build/rv32im/${prog}.elf"
done
