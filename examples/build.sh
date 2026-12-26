#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p build

# Locate ld.lld (prefer system ld.lld, fall back to rustc's bundled rust-lld)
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

CFLAGS=(--target=riscv32 -march=rv32i -mabi=ilp32 -O2 -ffreestanding -nostdlib -fno-builtin -fno-pic)

clang "${CFLAGS[@]}" -c start.S -o build/start.o

for prog in hello fib quicksort sieve isa_torture; do
  clang "${CFLAGS[@]}" -c "${prog}.c" -o "build/${prog}.o"
  "$LD_BIN" -T link.ld -nostdlib --gc-sections -o "build/${prog}.elf" build/start.o "build/${prog}.o"
  echo "Built examples/build/${prog}.elf"
done
