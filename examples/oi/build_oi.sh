#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p build/rv32i build/host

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

RV_FLAGS=(--target=riscv32 -march=rv32i -mabi=ilp32 -O2 -ffreestanding -nostdlib -fno-builtin -fno-pic -Wall -Wextra -Werror)
HOST_FLAGS=(-O2 -DLAINV_HOST -Wall -Wextra -Werror)

clang "${RV_FLAGS[@]}" -c ../start.S -o build/rv32i/start.o
clang "${RV_FLAGS[@]}" -c ../softmath.c -o build/rv32i/softmath.o

PROGS=(p18118_bomb p8819_galaxy p4779_dijkstra p7075_julian p1601_p3374_combo p1219_nqueens)

for prog in "${PROGS[@]}"; do
  # 1. Bare-metal RV32I ELF
  clang "${RV_FLAGS[@]}" -c "${prog}.c" -o "build/rv32i/${prog}.o"
  "$LD_BIN" -T ../link.ld -nostdlib --gc-sections -o "build/rv32i/${prog}.elf" \
    build/rv32i/start.o build/rv32i/softmath.o "build/rv32i/${prog}.o"
  # 2. Native x86-64 host binary (exact same C source!)
  clang "${HOST_FLAGS[@]}" "${prog}.c" -o "build/host/${prog}"
  echo "Built RV32I ELF + x86-64 host binary: ${prog}"
done

# 3. Compile & run exhaustive x86-64 differential stress & WA suite
# Rename softmath symbols on host so they don't collide with libgcc/compiler-rt
clang -O2 -fno-builtin -Wall -Wextra -Werror \
  -D__mulsi3=soft_mulsi3 -D__udivsi3=soft_udivsi3 -D__umodsi3=soft_umodsi3 \
  -D__divsi3=soft_divsi3 -D__modsi3=soft_modsi3 \
  -Dmemcpy=soft_memcpy -Dmemset=soft_memset \
  -c ../softmath.c -o build/host/softmath_host.o
clang -O2 -Wall -Wextra -Werror stress_tests.c build/host/softmath_host.o -o build/host/stress_tests
./build/host/stress_tests
