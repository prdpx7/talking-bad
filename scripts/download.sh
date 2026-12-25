#!/bin/sh
# Download the models the server needs into the repository root (models/, voices/). Safe to re-run.
#
#   scripts/download.sh            brain + speech-to-text + speech check + a stock Piper voice
#   scripts/download.sh brain      one part only: brain | stt | vad | voice
#
# Needs the Hugging Face CLI: `uv tool install huggingface_hub` gives `hf`.
# HF_REV picks another release of the Hugging Face repo (tags v1, v2, ...).
set -e
R=$(cd "$(dirname "$0")/.." && pwd)
cd "$R"

HF_REPO=${HF_REPO:-prdpx7/talking-bad}   # brain/, stt/ and tts/ (notes only)
HF_REV=${HF_REV:-v1}
BRAIN_FILE=${BRAIN_FILE:-talking-bad-brain-1.2b-q4_0.gguf}   # or -q8_0.gguf on a computer with more memory
VAD_URL=https://github.com/snakers4/silero-vad/raw/v6.2.1/src/silero_vad/data/silero_vad.onnx
PIPER_VOICE=en/en_US/lessac/medium/en_US-lessac-medium   # stock voice from rhasspy/piper-voices

need_hf() {
  command -v hf >/dev/null || { echo "hf not found. Install it: uv tool install huggingface_hub"; exit 1; }
}

brain() {
  need_hf
  hf download "$HF_REPO" "brain/$BRAIN_FILE" --revision "$HF_REV" --local-dir models
  echo "brain: models/brain/$BRAIN_FILE"
}

stt() {
  need_hf
  # Keep a model that is already there: the nightly loop may have put a fine-tune in models/moon-live.
  if [ -s models/moon-live/encoder.onnx ]; then echo "speech-to-text: models/moon-live/ already present"; return; fi
  # The repo folder is stt/; the server and the nightly loop use models/moon-live.
  hf download "$HF_REPO" --include "stt/*" --revision "$HF_REV" --local-dir models/.stt-download
  mkdir -p models/moon-live
  mv models/.stt-download/stt/* models/moon-live/
  rm -rf models/.stt-download
  echo "speech-to-text: models/moon-live/"
}

vad() {
  mkdir -p models/vad
  [ -s models/vad/silero_vad.onnx ] || curl -fL -o models/vad/silero_vad.onnx "$VAD_URL"
  echo "speech check: models/vad/silero_vad.onnx"
}

voice() {
  need_hf
  hf download rhasspy/piper-voices "$PIPER_VOICE.onnx" "$PIPER_VOICE.onnx.json" --local-dir models/piper-voices
  mkdir -p voices
  for p in max ada; do   # the example characters in server/personas.example.toml
    [ -f "voices/$p.onnx" ] || cp "models/piper-voices/$PIPER_VOICE.onnx" "voices/$p.onnx"
    [ -f "voices/$p.onnx.json" ] || cp "models/piper-voices/$PIPER_VOICE.onnx.json" "voices/$p.onnx.json"
  done
  echo "voices: voices/max.onnx, voices/ada.onnx (stock en_US-lessac-medium; train your own with docs/training.md)"
}

case ${1:-all} in
  all) brain; stt; vad; voice ;;
  brain|stt|vad|voice) "$1" ;;
  *) echo "usage: $0 [all|brain|stt|vad|voice]"; exit 1 ;;
esac
