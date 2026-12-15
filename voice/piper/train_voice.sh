#!/bin/sh
# Fine-tunes a Piper voice for one persona on its Chatterbox-rendered set (voice/teacher/make_piper_set.py),
# then exports ONNX for the Pi (edge_server.py: persona `piper = "path.onnx"`).
#
# Usage: voice/piper/train_voice.sh PERSONA [EPOCHS]
# Needs: a piper1-gpl checkout with its training venv (PIPER_DIR, default ../piper1-gpl next to this repo)
#        and the lessac medium checkpoint (rhasspy/piper-checkpoints, dataset repo) under $PIPER_DIR/ckpt.
# Output: data/piper/PERSONA/run (checkpoints, resumable: run again to continue) and PERSONA.onnx(.json).
set -e
P=${1:?usage: train_voice.sh PERSONA [EPOCHS]}
EPOCHS=${2:-600}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
PIPER_DIR=${PIPER_DIR:-$REPO/../piper1-gpl}
PY=$PIPER_DIR/.venv/bin/python
D=$REPO/data/piper/$P
BASE=$(find "$PIPER_DIR/ckpt" -name '*.ckpt' | head -1)
# piper wants "file.wav|text"; use the cleaned list (voice/piper/clean_set.py) when there is one
META=$D/metadata.csv
[ -f "$D/metadata-clean.csv" ] && META=$D/metadata-clean.csv
sed 's/^\([^|]*\)|/\1.wav|/' "$META" > "$D/train.csv"
LAST=$(ls -t "$D"/run/lightning_logs/version_*/checkpoints/*.ckpt 2>/dev/null | head -1 || true)
if [ -n "$LAST" ]; then START="--ckpt_path $LAST"; else START="--model.warmstart_ckpt $BASE"; fi
cd "$PIPER_DIR"
"$PY" -m piper_tts.train fit \
  --data.voice_name "$P" --data.csv_path "$D/train.csv" --data.audio_dir "$D/wavs" \
  --model.sample_rate 22050 --data.espeak_voice en-us --data.cache_dir "$D/cache" \
  --data.config_path "$D/config.json" --data.batch_size 32 --trainer.max_epochs "$EPOCHS" \
  --trainer.default_root_dir "$D/run" $START
CK=$(ls -t "$D"/run/lightning_logs/version_*/checkpoints/*.ckpt | head -1)
"$PY" -m piper_tts.train.export_onnx --checkpoint "$CK" --output-file "$D/$P.onnx"
cp "$D/config.json" "$D/$P.onnx.json"
echo "wrote $D/$P.onnx"
