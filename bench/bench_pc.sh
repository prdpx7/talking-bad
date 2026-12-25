#!/bin/bash
# The whole voice stack on the PC (llama.cpp on the GPU), for fast benchmark rounds; the Pi stays the final gate.
# Speech-to-text, the speech check and the voices run on the CPU with the Pi's package versions, so they hear
# what the Pi hears; the brain and chat models run on CUDA (same GGUF files, small numeric differences).
#
# usage: bench/bench_pc.sh start|stop
# env:   BRAIN_MODEL, CHAT_MODEL (paths under data/bench-pc or absolute), ONE=1 (one-model brain in CHAT_MODEL),
#        NGL (llama.cpp GPU layers, default 99; 0 = CPU only),
#        VAD=0 (speech check off), MOONSHINE (speech-to-text folder), LLAMA (llama.cpp bin folder)
# setup: data/bench-pc holds copies of the live models, voices, voice-cache, personas.toml and where-cache.json
#        from the Pi, plus .venv (uv: numpy, onnxruntime, piper-tts, tokenizers at the Pi's versions).
# Ports: brain 8392, chat 8394, edge 8866 (TEST_HOOKS=1). Then: bench/tvbench.py --edge http://127.0.0.1:8866
set -e
R=$(cd "$(dirname "$0")/.." && pwd)
B=$R/data/bench-pc
LLAMA=${LLAMA:-$HOME/.unsloth/llama.cpp/build/bin}
mkdir -p "$B/run" "$B/slots" "$B/turns"
stop() {
  for f in "$B"/run/*.pid; do [ -f "$f" ] && { kill "$(cat "$f")" 2>/dev/null || true; }; command rm -f "$f"; done
  pkill -f "$B/.venv/bin/python edge_server.py" 2>/dev/null || true  # a test edge whose pid file was lost
  sleep 1
  if ss -ltn | grep -qE ":(8392|8394|8866) "; then echo "a bench port is still in use" >&2; exit 1; fi
}
case $1 in
start)
  stop
  BRAIN_MODEL=${BRAIN_MODEL:-models/brain/lfm350c5b-Q4_K_M.gguf}
  CHAT_MODEL=${CHAT_MODEL:-models/brain/LFM2.5-1.2B-Instruct-Q4_K_M.gguf}
  cd "$B"
  nohup "$LLAMA/llama-server" -m "$BRAIN_MODEL" --host 127.0.0.1 --port 8392 -ngl ${NGL:-99} -np 1 -c 2048 \
    --slot-save-path "$B/slots" > run/brain.log 2>&1 & echo $! > run/brain.pid
  nohup "$LLAMA/llama-server" -m "$CHAT_MODEL" --host 127.0.0.1 --port 8394 -ngl ${NGL:-99} --parallel 4 -c 32768 \
    --slot-save-path "$B/slots" > run/chat.log 2>&1 & echo $! > run/chat.pid
  for p in 8392 8394; do for i in $(seq 1 120); do curl -sf http://127.0.0.1:$p/health >/dev/null && break; sleep 1; done; done
  if [ "$ONE" = 1 ]; then MODEL_ENV="ONEBRAIN_URL=http://127.0.0.1:8394"; else MODEL_ENV="CHAT_URL=http://127.0.0.1:8394"; fi
  VAD_ENV="VAD=$B/models/silero_vad.onnx"; [ "$VAD" = 0 ] && VAD_ENV="VAD="
  (cd "$R/server" && env WHERE_CACHE="$B/where-cache.json" VOICE_CACHE="$B/voice-cache" TURN_LOG="$B/turns" \
    MOONSHINE="${MOONSHINE:-$B/models/moon-20261214}" TV_CONFIG="$B/personas.toml" PORT=8866 $MODEL_ENV "$VAD_ENV" \
    LLM_URL=http://127.0.0.1:8392/v1 TEST_HOOKS=1 PYTHONUNBUFFERED=1 STATEFUL_RULES=0 BRAIN_LEGACY=0 INDIAN_TITLES="$R/data/brain/indian-titles.json" \
    nohup "$B/.venv/bin/python" edge_server.py > "$B/run/edge.log" 2>&1 & echo $! > "$B/run/edge.pid")
  for i in $(seq 1 90); do curl -sf http://127.0.0.1:8866/health >/dev/null && break; sleep 1; done
  sleep 5
  echo "pc bench stack up: $(curl -s http://127.0.0.1:8866/health)";;
stop) stop; echo stopped;;
*) echo "usage: $0 start|stop"; exit 2;;
esac
