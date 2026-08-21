#!/usr/bin/env bash
#
# Starts the API and the web UI together, and shuts both down on Ctrl-C.
#
#   ./run.sh
#
set -euo pipefail

cd "$(dirname "$0")"

VENV_PY=".venv/bin/python"
MODEL="models/pose_landmarker_full.task"
API_PORT="${API_PORT:-8000}"

if [[ ! -x "$VENV_PY" ]]; then
  echo "error: virtualenv missing. Run:"
  echo "  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  exit 1
fi

if [[ ! -f "$MODEL" ]]; then
  echo "Downloading the pose model (~9 MB)..."
  mkdir -p models
  curl -sSL -o "$MODEL" \
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
fi

if [[ ! -d "web/node_modules" ]]; then
  echo "Installing frontend dependencies..."
  (cd web && npm install)
fi

command -v ffmpeg >/dev/null 2>&1 || \
  echo "note: ffmpeg not found — exports will have no audio (brew install ffmpeg)"

API_PID=""
VITE_PID=""

cleanup() {
  trap - EXIT INT TERM
  if [[ -n "$API_PID" ]]; then
    kill "$API_PID" 2>/dev/null || true
  fi
  if [[ -n "$VITE_PID" ]]; then
    kill "$VITE_PID" 2>/dev/null || true
  fi
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

"$VENV_PY" -m uvicorn server.main:app --host 127.0.0.1 --port "$API_PORT" &
API_PID=$!

(cd web && npm run dev) &
VITE_PID=$!

echo ""
echo "  API  →  http://127.0.0.1:${API_PORT}"
echo "  App  →  http://localhost:5173"
echo ""

wait "$API_PID" "$VITE_PID" 2>/dev/null || true
