#!/usr/bin/env bash
# NAVI OS one-click launcher for Lain-V RV32IM Reference and Neural CUDA backends.
# Never modifies navios/build/navios_disk.img directly; copies it to --disk (or a temp image).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BACKEND="ref"
PORT="18080"
DISK_PATH=""
MODE="interactive"
STOP_ON_MISMATCH=1
CUDA_W4=""
CUDA_MDU=""
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: navios/run_navios.sh [OPTIONS] [-- <extra lainv-cli args>]

Options:
  --backend <ref|cuda-w8a16|cuda-fp16|cuda-w8a16-v2|cuda-fp16-v2>
                                         Execution backend (default: ref)
  --port <port>                          Host loopback HTTP port for guest port 80 (default: 18080)
  --disk <path>                          Disk image path; copies navios/build/navios_disk.img if missing
  --interactive                          Interactive UART Shell via stdin (default)
  --demo                                 Run scripted non-interactive showcase and shut down
  --cuda-w4 <path>                       Override W=4 neural CPU binary path
  --cuda-mdu <path>                      Override Radix-4 neural MDU binary path
  --no-stop-on-mismatch                  Do not pass --stop-on-mismatch on CUDA backends
  -h, --help                             Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend)
      BACKEND="$2"; shift 2 ;;
    --port)
      PORT="$2"; shift 2 ;;
    --disk)
      DISK_PATH="$2"; shift 2 ;;
    --interactive)
      MODE="interactive"; shift ;;
    --demo)
      MODE="demo"; shift ;;
    --cuda-w4)
      CUDA_W4="$2"; shift 2 ;;
    --cuda-mdu)
      CUDA_MDU="$2"; shift 2 ;;
    --no-stop-on-mismatch)
      STOP_ON_MISMATCH=0; shift ;;
    -h|--help)
      usage; exit 0 ;;
    --)
      shift; EXTRA_ARGS+=("$@"); break ;;
    *)
      echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

CLI_BIN="${REPO_ROOT}/target/release/lainv-cli"
KERNEL_ELF="${REPO_ROOT}/navios/build/navi_kernel.elf"
BASE_DISK="${REPO_ROOT}/navios/build/navios_disk.img"

if [[ ! -x "${CLI_BIN}" ]]; then
  echo "Missing ${CLI_BIN}; build with: cargo build --release --bin lainv-cli" >&2
  exit 1
fi
if [[ ! -f "${KERNEL_ELF}" || ! -f "${BASE_DISK}" ]]; then
  echo "Missing NAVI OS build artifacts; build with: ./navios/build_navios.sh" >&2
  exit 1
fi

TEMP_DISK=""
cleanup() {
  if [[ -n "${TEMP_DISK}" && -f "${TEMP_DISK}" ]]; then
    rm -f "${TEMP_DISK}"
  fi
}
trap cleanup EXIT

if [[ -z "${DISK_PATH}" ]]; then
  TEMP_DISK="$(mktemp /tmp/navios_run_XXXXXX.img)"
  cp "${BASE_DISK}" "${TEMP_DISK}"
  DISK_PATH="${TEMP_DISK}"
elif [[ ! -f "${DISK_PATH}" ]]; then
  mkdir -p "$(dirname "${DISK_PATH}")"
  cp "${BASE_DISK}" "${DISK_PATH}"
  echo "[run_navios] initialized disk copy: ${DISK_PATH}"
fi

CMD=("${CLI_BIN}" "${KERNEL_ELF}" "--backend" "${BACKEND}" "--disk" "${DISK_PATH}" "--net-http" "127.0.0.1:${PORT}" "--max-cycles" "0")

case "${BACKEND}" in
  ref)
    ;;
  cuda-w8a16|cuda-w8a16-v2|cuda-gpuvm-w8a16)
    W4="${CUDA_W4:-${REPO_ROOT}/runs/exported_fast/lainv_w4_w8a16.bin}"
    MDU="${CUDA_MDU:-${REPO_ROOT}/runs/exported_fast/lainv_mdu_w8a16.bin}"
    if [[ ! -f "${W4}" || ! -f "${MDU}" ]]; then
      echo "Missing CUDA W8A16 binaries: ${W4} / ${MDU}" >&2
      exit 1
    fi
    CMD+=("--cuda-w4" "${W4}" "--cuda-mdu" "${MDU}")
    if [[ "${STOP_ON_MISMATCH}" -eq 1 ]]; then
      CMD+=("--stop-on-mismatch")
    fi
    ;;
  cuda-fp16|cuda-fp16-v2|cuda-gpuvm-fp16)
    W4="${CUDA_W4:-${REPO_ROOT}/runs/exported_fast/lainv_w4_fp16.bin}"
    MDU="${CUDA_MDU:-${REPO_ROOT}/runs/exported_fast/lainv_mdu_fp16.bin}"
    if [[ ! -f "${W4}" || ! -f "${MDU}" ]]; then
      echo "Missing CUDA FP16 binaries: ${W4} / ${MDU}" >&2
      exit 1
    fi
    CMD+=("--cuda-w4" "${W4}" "--cuda-mdu" "${MDU}")
    if [[ "${STOP_ON_MISMATCH}" -eq 1 ]]; then
      CMD+=("--stop-on-mismatch")
    fi
    ;;
  *)
    echo "Unsupported backend: ${BACKEND} (expected ref, cuda-w8a16[-v2], cuda-fp16[-v2], or cuda-gpuvm-*)" >&2
    exit 2
    ;;
esac

if [[ "${MODE}" == "demo" ]]; then
  DEMO_CMDS=$'uname\nfree\nneural\nipc\nmargin\nshadow\nrun /bin/hello.elf\nrun /bin/queens.elf 8\nrun /bin/calc.elf 2+3*4\nrun /bin/life.elf 2 blinker\nfsck\nshutdown\n'
  CMD+=("--uart-cmd" "${DEMO_CMDS}")
else
  CMD+=("--uart-stdin")
fi

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

echo "[run_navios] backend=${BACKEND} mode=${MODE} http=http://127.0.0.1:${PORT}/ disk=${DISK_PATH}"
"${CMD[@]}"
