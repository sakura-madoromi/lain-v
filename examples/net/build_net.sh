#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p build

# Locate ld.lld (prefer system ld.lld, fall back to rustc's bundled ld.lld)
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

COMMON_FLAGS=(
  --target=riscv32
  -mabi=ilp32
  -O2
  -ffreestanding
  -nostdlib
  -fno-builtin
  -fno-pic
  -Wall
  -Wextra
  -Werror
)

build_variant() {
  local march="$1"
  local tag="$2"
  shift 2
  local extra_flags=("$@")
  local out_elf="build/${tag}.elf"
  local start_obj="build/start_${tag}.o"
  local main_obj="build/${tag}.o"

  clang "${COMMON_FLAGS[@]}" "-march=${march}" -c ../start.S -o "$start_obj"
  clang "${COMMON_FLAGS[@]}" "-march=${march}" "${extra_flags[@]}" -c lain_netd.c -o "$main_obj"
  "$LD_BIN" -T ../link.ld -nostdlib --gc-sections -o "$out_elf" "$start_obj" "$main_obj"

  echo "Built examples/net/${out_elf} (-march=${march})"

  if command -v llvm-nm >/dev/null 2>&1; then
    local undefs
    undefs="$(llvm-nm -u "$out_elf" || true)"
    if [ -n "$undefs" ]; then
      echo "ERROR: unexpected undefined symbols in ${out_elf}:" >&2
      echo "$undefs" >&2
      exit 1
    fi
  fi

  if command -v llvm-size >/dev/null 2>&1; then
    llvm-size "$out_elf"
    local total
    total="$(llvm-size -B "$out_elf" | awk 'NR==2 {print $4}')"
    if [ "${total:-0}" -ge 65536 ]; then
      echo "ERROR: ${out_elf} exceeds 64 KB RAM (${total} bytes)" >&2
      exit 1
    fi
  fi
}

build_variant rv32im lain_netd
build_variant rv32i  lain_netd_rv32i
build_variant rv32im lain_present -DLAIN_PRESENT_HTML
