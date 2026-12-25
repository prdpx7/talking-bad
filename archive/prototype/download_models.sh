#!/bin/sh
# Download the speech-to-text and text-to-speech models into server/models/.
set -e
cd "$(dirname "$0")"
mkdir -p models/piper
if [ ! -d models/moonshine-base-en ]; then
    curl -sSfL https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-moonshine-base-en-int8.tar.bz2 \
        | tar xj -C models
    mv models/sherpa-onnx-moonshine-base-en-int8 models/moonshine-base-en
    rm -rf models/moonshine-base-en/test_wavs
fi
for f in en_US-lessac-medium.onnx en_US-lessac-medium.onnx.json; do
    [ -f models/piper/$f ] || curl -sSfL -o models/piper/$f \
        "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/$f"
done
echo "models ready in $(pwd)/models"
