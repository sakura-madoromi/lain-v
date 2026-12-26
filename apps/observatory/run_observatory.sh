#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$APP_DIR/../.." && pwd)"

MODE="tauri"
PORT="18765"
UI_PORT="4173"

usage() {
  cat <<'EOF'
Usage: ./apps/observatory/run_observatory.sh [OPTIONS]

Options:
  --mode tauri|web    Launch mode (default: tauri)
  --port <N>          Backend loopback HTTP/WS port (default: 18765)
  --ui-port <N>       Frontend preview port in web mode (default: 4173)
  -h, --help          Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="${2:-}"
      shift 2
      ;;
    --mode=*)
      MODE="${1#*=}"
      shift
      ;;
    --port)
      PORT="${2:-}"
      shift 2
      ;;
    --port=*)
      PORT="${1#*=}"
      shift
      ;;
    --ui-port)
      UI_PORT="${2:-}"
      shift 2
      ;;
    --ui-port=*)
      UI_PORT="${1#*=}"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ "$MODE" != "tauri" && "$MODE" != "web" ]]; then
  echo "Invalid --mode '$MODE' (expected 'tauri' or 'web')" >&2
  exit 1
fi

PIDS=()
cleanup() {
  local code=$?
  for pid in "${PIDS[@]:-}"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    fi
  done
  exit "$code"
}
trap cleanup EXIT INT TERM

ensure_dist() {
  if [[ ! -d "$APP_DIR/dist" ]]; then
    echo "[observatory] Building frontend bundle..."
    pnpm --dir "$APP_DIR" build
  fi
}

if [[ "$MODE" == "tauri" ]]; then
  ensure_dist
  echo "[observatory] Launching Tauri 2 desktop app (LAINV_PORT=${PORT})..."
  LAINV_REPO_ROOT="$REPO_ROOT" LAINV_PORT="$PORT" \
    cargo run --manifest-path "$APP_DIR/src-tauri/Cargo.toml"
  exit 0
fi

# --mode web
ensure_dist

SERVER_BIN=""
if [[ -x "$REPO_ROOT/target/release/lainv-observatory-server" ]]; then
  SERVER_BIN="$REPO_ROOT/target/release/lainv-observatory-server"
elif [[ -x "$REPO_ROOT/target/debug/lainv-observatory-server" ]]; then
  SERVER_BIN="$REPO_ROOT/target/debug/lainv-observatory-server"
fi

if [[ -n "$SERVER_BIN" ]]; then
  echo "[observatory] Starting backend: $SERVER_BIN --port $PORT"
  "$SERVER_BIN" --port "$PORT" --repo-root "$REPO_ROOT" &
else
  echo "[observatory] Starting backend via cargo run --release --bin lainv-observatory-server -- --port $PORT"
  cargo run --release --manifest-path "$REPO_ROOT/Cargo.toml" \
    --bin lainv-observatory-server -- --port "$PORT" --repo-root "$REPO_ROOT" &
fi
PIDS+=($!)

echo "[observatory] Waiting for backend health at http://127.0.0.1:${PORT}/api/health ..."
for _ in $(seq 1 60); do
  if curl -fsS --noproxy '*' "http://127.0.0.1:${PORT}/api/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.25
done

echo "[observatory] Starting Vite preview on http://127.0.0.1:${UI_PORT} ..."
if [[ -x "$APP_DIR/node_modules/.bin/vite" ]]; then
  "$APP_DIR/node_modules/.bin/vite" preview "$APP_DIR" --host 127.0.0.1 --port "$UI_PORT" --strictPort &
else
  pnpm --dir "$APP_DIR" exec vite preview --host 127.0.0.1 --port "$UI_PORT" --strictPort &
fi
PIDS+=($!)

echo ""
echo "================================================================"
echo "  Lain-V Observatory (Web / Chromium WebGPU mode)"
echo "  URL:     http://127.0.0.1:${UI_PORT}/?port=${PORT}"
echo "  Backend: http://127.0.0.1:${PORT}/api/health"
echo "  Press Ctrl+C to stop both processes cleanly."
echo "================================================================"
echo ""

wait -n "${PIDS[@]}"
