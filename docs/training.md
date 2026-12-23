# Training the models

Four kinds of model run on the server. You train each one on a GPU computer and copy it to the server.
For each model, this page gives the data, the commands, the gate and the deploy steps. The reasons for
each choice and the measured results are in `docs/architecture.md` and `docs/explainer.html`.

| Model | What runs on the server | Training script | Time on an RTX 5090 |
|---|---|---|---|
| Speech-to-text | Moonshine, ONNX on the CPU | `voice/speech/train_moonshine.py` | About 5 minutes for the v2 model, 6 epochs. |
| Brain | A small LLM, GGUF in llama.cpp. It writes the action and the reply. | `voice/teacher/train_onebrain.py` | Not recorded for each run. See the run log. |
| Character voices | Piper, ONNX on the CPU | `voice/piper/train_voice.sh` | 600 epochs by default. Not timed here. |
| Fixed lines | WAV files rendered ahead of time | `voice/teacher/render_lines.py` | Minutes. |

These rules apply to every model:

- Never train on a test set. The three test sets are `data/testset/real.jsonl` with real turns,
  `live.jsonl` with clips from real use, and `hinglish.jsonl`. Every data builder skips their clips and
  sentences. Before you train, check that no training row has the audio or text of a test clip.
- Give every run a new name and keep its results. Compare it with the live model on the same test sets.
- Deploy a model only when it is no worse than the live model on every gate. Each section lists its gates.
- Train voices only on recordings you have the right to use.

## Environments

| Folder | Environment | Used for |
|---|---|---|
| `voice/teacher/` | A uv project with Python 3.11 and PyTorch for CUDA 13.2. Set it up with `cd voice/teacher && uv sync`. `docs/voice-teacher.md` has the details. | Data builders, speech-to-text v1, Chatterbox and Whisper labels. |
| Unsloth | An Unsloth install from `unsloth.ai`. | The brain fine-tune. |
| `piper1-gpl` | A checkout of piper1-gpl next to this repository, with its own training venv. `PIPER_DIR` points at it. | Piper voices. |
| `pipeline/` | A uv project with CUDA 12.8. Run its scripts through `pipeline/run.sh`. | Optional. Builds voice datasets from video. See `docs/voice-pipeline.md`. |

## Speech-to-text

The live model is Moonshine base, with 61M parameters. It is fine-tuned on Hinglish and on the voices of
the people at home.

1. Build the data. The training list is `data/speech/manifest.jsonl`. Each row is one clip:
   `{audio, text, source}`.

   ```sh
   cd voice/teacher
   uv run ../speech/make_corpus.py --synthetic 3000 --fleurs 1500 --household-copies 20
   uv run ../speech/make_realuse.py --n 3000
   uv run ../speech/make_heldout.py --n 150
   ```

   - `make_corpus.py` adds Hinglish spoken by a TTS model, Hindi read speech from FLEURS, and your own
     recordings.
   - `make_realuse.py` adds English commands that start with a character name, the way people say them.
   - `make_heldout.py` builds the Hinglish test set. Never train on it.

   Put your own recordings in `data/voice-samples/<recN>/`, one WAV file and its transcript for each
   command. The nightly loop in step 4 adds real TV turns.

2. Train: `uv run ../speech/train_moonshine.py --model UsefulSensors/moonshine-base --out moon-base`.
   The defaults are 8 epochs, learning rate 5e-5 and batch 32. Household clips are repeated 3 times. Later
   rounds start from the last model: `--model data/speech/models/<previous> --epochs 2 --lr 2e-5`.

3. Gate: `uv run ../speech/bench_real.py data/speech/models/<name>` measures the word error rate
   and how often the character name comes out right, on the real test set. The nightly loop also checks
   the Hinglish set. Ship the model only if the real-turn error rate and names are no worse than the live
   model, and the Hinglish error rate is at most 1 point worse.

4. Export and deploy: `uv run ../speech/export_moonshine.py --model <name>` writes `encoder.onnx`,
   `decoder.onnx` and `tokenizer.json` to `data/speech/onnx/<name>/`. Copy that folder to the server as
   `models/<name>`, point the `models/moon-live` link at it, and restart `tv-edge`.

   `voice/speech/loop_stt.py` runs steps 2 to 4 every night on new real turns. Whisper large-v3-turbo
   labels the turns. Your own corrections in `data/speech/human-labels.jsonl` replace Whisper's labels.
   Then the loop fine-tunes, gates and deploys.

### Moonshine Streaming small, the v2 candidate

The v2 model is not live. `voice/speech/train_moonshine_v2.py` trains Moonshine Streaming small, with
123M parameters, using the same recipe. The streaming model needs newer packages, so it has its own
environment:

```sh
mkdir -p voice/moonv2 && cd voice/moonv2
uv venv --python 3.12 .venv
uv pip install --python .venv torch --index-url https://download.pytorch.org/whl/cu132
uv pip install --python .venv "moonshine-voice[finetune]" soundfile
.venv/bin/python ../speech/train_moonshine_v2.py --out v2s-run1 --epochs 6     # saves a checkpoint per epoch
```

Score every epoch on the test sets and keep the epoch with the lowest error rate. Then export and
quantize it:

```sh
.venv/bin/python -m moonshine_voice.lora --export --model runs/v2s-run1/ep2 --graphs all \
  --tokenizer-bin <stock model folder>/tokenizer.bin --output-dir export/v2s-run1
git clone --depth 1 https://github.com/moonshine-ai/moonshine.git ../../../moonshine   # for its scripts
bash ../../../moonshine/scripts/quantize-streaming-model.sh export/v2s-run1   # needs onnx, onnxruntime, onnx-shrink-ray
```

The edge server cannot run this model yet. It runs v1 through `server/moonshine_onnx.py`. The status and
numbers are in `docs/architecture.md`.

## Brain

The brain is a small LLM. The live stack uses LFM2.5-1.2B. It reads the TV state and the user's line, then
writes one JSON action line and the character's spoken reply. `server/onebrain.py` defines the format.

1. Build the data. A teacher LLM writes whole evenings of TV use, and each one is checked against gold
   labels:

   ```sh
   cd voice/teacher
   uv run make_evenings.py --n 6000 --llm http://127.0.0.1:8800 --workers 16
   uv run noisy_turns.py --in evenings.jsonl     # optional
   ```

   The teacher is any capable local model behind an OpenAI-style API on port 8800, such as llama-server
   or vLLM. `noisy_turns.py` replaces about 28% of the user lines with real speech-to-text output, so the
   brain learns from misheard text. Run one GPU job at a time. Stop the teacher server before training.

2. Train in the Unsloth environment:
   `<unsloth python> train_onebrain.py --model <LFM2.5-1.2B-Instruct folder or Hugging Face id> --out one-run1`.
   It trains a LoRA with rank 64 for 2 epochs, merges it, and writes
   `data/brain/models/one-run1-BF16.gguf`, `-Q8_0.gguf` and `-Q4_0.gguf` with llama.cpp's converter.

3. Gate: start a test edge server with the new model, with `TEST_HOOKS=1` and a port other than 8765.
   Then run `python3 tools/tvbench.py --edge http://<server>:8766 --name one-run1`. The suites are typed
   commands, audio, live clips, memory over an evening, and rude lines. `--oracle` sends the human
   transcripts in place of the audio. This separates speech-to-text errors from brain errors.
   `tools/bench_pc.sh start` runs the same stack on the PC's GPU for faster rounds. The Pi is the final
   gate. Never point a benchmark at the live port.

4. Deploy: copy the Q4_0 GGUF file to the server's `models/brain/`, set `CHAT_MODEL` in `mode-one.env`,
   and run `systemctl --user restart tv-chat tv-edge`.

## Character voices

Piper is fast enough for the Pi, but it cannot clone a voice. So each character gets its own Piper voice,
trained on speech from Chatterbox, a larger teacher model that can clone voices.

1. Set up the teacher. Chatterbox clones a voice from a short reference clip. `docs/voice-teacher.md`
   covers the setup and the reference clips.
2. Build the training set: `cd voice/teacher && uv run make_piper_set.py --n 1200 --persona <name>`.
   Then drop the clips that Whisper cannot read back: `uv run ../piper/clean_set.py <name> --max-cer 0.1`.
3. Train: `voice/piper/train_voice.sh <name> 600`. It fine-tunes from the lessac medium checkpoint. Run it
   again to resume. It writes `data/piper/<name>/<name>.onnx` and `<name>.onnx.json`.
4. Gate: `uv run ../piper/judge_voice.py <name> <candidate.onnx>` measures how well Whisper understands
   the voice and how close it sounds to the teacher. Listen before you deploy. `voice/piper/make_listen_set.py`
   builds a set of clips, and `tools/listen_server.py` serves them as a web page.
5. Deploy: copy the two files to the server's `voices/` folder. In `personas.toml`, set
   `piper = "voices/<name>.onnx"` for the character.

## Fixed lines

Short fixed replies, such as "YouTube, coming up.", greetings and jokes, are rendered ahead of time with
the teacher voice. They sound better than Piper and play at once.

```sh
cd voice/teacher && uv run render_lines.py --verify    # writes data/voice-cache/<persona>/*.wav and index.json
```

Copy `data/voice-cache/` to the server's `voice-cache/` folder and restart `tv-edge`.
