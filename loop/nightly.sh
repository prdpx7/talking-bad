#!/bin/sh
# Nightly loop (systemd user timer talking-bad-nightly.timer): speech-to-text from real TV turns.
# Report: data/loop/<date>.md. Deploys only past the gate in train/stt/loop_stt.py.
R=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$R/data/logs"
# PI_HOST (ssh target of the Pi) and PI_DIR (the stack folder on the Pi) live in untracked data/local.env.
[ -f "$R/data/local.env" ] && set -a && . "$R/data/local.env" && set +a
cd "$R/train" && exec uv run --with onnxscript --with onnx --with onnxruntime stt/loop_stt.py \
  >> "$R/data/logs/nightly.log" 2>&1
