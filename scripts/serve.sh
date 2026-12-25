#!/bin/sh
# Run the whole stack from this checkout on one Linux computer (a Pi 5 or a PC), in the foreground.
# For a server that starts on boot, use the systemd units in server/deploy/ (docs/setup.md).
#
#   scripts/serve.sh setup     once: Python environment for the server and a CPU build of llama-server
#   scripts/serve.sh           start the brain (llama-server), the edge server and telemetry; Ctrl-C stops all
#
# Models come from scripts/download.sh. Characters: data/personas.toml if it exists, else the example.
# Ports: 8765 edge server (the TV app connects here), 8770 telemetry, 8284 brain (local only).
set -e
R=$(cd "$(dirname "$0")/.." && pwd)
cd "$R"

LLAMA_SERVER=${LLAMA_SERVER:-$R/llama.cpp/build/bin/llama-server}
BRAIN=${BRAIN:-$(ls models/brain/*.gguf 2>/dev/null | head -1)}
THREADS=${THREADS:-4}
if [ -z "$TV_CONFIG" ]; then
  TV_CONFIG=$R/server/personas.example.toml
  [ -f data/personas.toml ] && TV_CONFIG=$R/data/personas.toml
fi

setup() {
  command -v uv >/dev/null || { echo "uv not found: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
  [ -d .venv-server ] || uv venv --python 3.12 .venv-server
  uv pip install --python .venv-server -r server/requirements-edge.txt
  if [ ! -x "$LLAMA_SERVER" ]; then
    [ -d llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp
    cmake -S llama.cpp -B llama.cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON
    cmake --build llama.cpp/build --target llama-server -j"$THREADS"
  fi
  echo "setup done. Next: scripts/download.sh, then scripts/serve.sh"
}

check() {
  missing=""
  [ -x "$LLAMA_SERVER" ] || missing="$missing llama-server (scripts/serve.sh setup)"
  [ -x .venv-server/bin/python ] || missing="$missing .venv-server (scripts/serve.sh setup)"
  [ -n "$BRAIN" ] && [ -f "$BRAIN" ] || missing="$missing brain (scripts/download.sh brain)"
  [ -f models/moon-live/encoder.onnx ] || missing="$missing speech-to-text (scripts/download.sh stt)"
  [ -f models/vad/silero_vad.onnx ] || missing="$missing speech-check (scripts/download.sh vad)"
  # Each character's Piper voice; paths in the config are relative to server/.
  for v in $(sed -n 's/^piper *= *"\([^"]*\)".*/\1/p' "$TV_CONFIG" | sort -u); do
    [ -f "server/$v" ] && [ -f "server/$v.json" ] || missing="$missing voice:$v (from $TV_CONFIG)"
  done
  if [ -n "$missing" ]; then echo "missing:$missing"; exit 1; fi
}

serve() {
  check
  mkdir -p turns voice-cache slots
  # Background jobs of sh ignore INT, so the Python servers need TERM; llama-server stops on INT.
  trap 'trap - INT TERM EXIT; kill -TERM 0 2>/dev/null; kill -INT 0 2>/dev/null; wait' INT TERM EXIT
  echo "brain: $BRAIN"
  "$LLAMA_SERVER" -m "$BRAIN" --host 127.0.0.1 --port 8284 -t "$THREADS" --parallel 4 -c 32768 \
    --slot-save-path "$R/slots" &
  (cd server && ONEBRAIN_URL=http://127.0.0.1:8284 ONE_MODEL=1 STATEFUL_RULES=0 WEB_ANSWER=snippet \
    MOONSHINE="$R/models/moon-live" VAD="$R/models/vad/silero_vad.onnx" EARLY_STT=0.3 \
    TV_CONFIG="$TV_CONFIG" TURN_LOG="$R/turns" VOICE_CACHE="$R/voice-cache" WHERE_CACHE="$R/where-cache.json" \
    PORT=8765 PYTHONUNBUFFERED=1 \
    exec "$R/.venv-server/bin/python" edge_server.py) &
  (cd server && TURN_LOG="$R/turns" EDGE_URL=http://127.0.0.1:8765 CHAT_URL=http://127.0.0.1:8284 \
    ONE_MODEL=1 TELEMETRY_PORT=8770 PYTHONUNBUFFERED=1 exec "$R/.venv-server/bin/python" telemetry.py) &
  echo "edge server :8765, telemetry http://$(hostname -I 2>/dev/null | cut -d' ' -f1):8770. Ctrl-C stops all."
  wait
}

case ${1:-serve} in
  setup) setup ;;
  serve) serve ;;
  check) check && echo "all models present" ;;
  *) echo "usage: $0 [setup|serve|check]"; exit 1 ;;
esac
