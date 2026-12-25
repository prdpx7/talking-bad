# Training the models

Four kinds of model run on the server. You train each one on a GPU computer and copy it to the server.
For each model, this page gives the data, the commands, the gate and the deploy steps. The reasons for
each choice and the measured results are in `docs/architecture.md` and `docs/explainer.html`.

| Model | What runs on the server | Training script | Time on an RTX 5090 |
|---|---|---|---|
| Speech-to-text | Moonshine, ONNX on the CPU | `train/stt/train_moonshine.py` | About 5 minutes for the v2 model, 6 epochs. |
| Brain | A small LLM, GGUF in llama.cpp. It writes the action and the reply. | `train/brain/train_onebrain.py` | Not recorded for each run. See the run log. |
| Character voices | Piper, ONNX on the CPU | `train/voice/train_voice.sh` | 600 epochs by default. Not timed here. |
| Fixed lines | WAV files rendered ahead of time | `train/voice/render_lines.py` | Minutes. |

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
| `train/` | A uv project with Python 3.11 and PyTorch for CUDA 13.2. Set it up with `cd train && uv sync`. `docs/voice-teacher.md` has the details. | Data builders, speech-to-text v1, Chatterbox and Whisper labels. |
| Unsloth | An Unsloth install from `unsloth.ai`. | The brain fine-tune. |
| `piper1-gpl` | A checkout of piper1-gpl next to this repository, with its own training venv. `PIPER_DIR` points at it. | Piper voices. |
| `train/dataset/` | A uv project with CUDA 12.8. Run its scripts through `train/dataset/run.sh`. | Optional. Builds voice datasets from video. See `docs/voice-pipeline.md`. |

## Speech-to-text

The live model is Moonshine base, with 61M parameters. It is fine-tuned on Hinglish and on the voices of
the people at home.

1. Build the data. The training list is `data/speech/manifest.jsonl`. Each row is one clip:
   `{audio, text, source}`.

   ```sh
   cd train
   uv run stt/make_corpus.py --synthetic 3000 --fleurs 1500 --household-copies 20
   uv run stt/make_realuse.py --n 3000
   uv run stt/make_heldout.py --n 150
   ```

   - `make_corpus.py` adds Hinglish spoken by a TTS model, Hindi read speech from FLEURS, and your own
     recordings.
   - `make_realuse.py` adds English commands that start with a character name, the way people say them.
   - `make_heldout.py` builds the Hinglish test set. Never train on it.

   Put your own recordings in `data/voice-samples/<recN>/`, one WAV file and its transcript for each
   command. The nightly loop in step 4 adds real TV turns.

2. Train: `uv run stt/train_moonshine.py --model UsefulSensors/moonshine-base --out moon-base`.
   The defaults are 8 epochs, learning rate 5e-5 and batch 32. Household clips are repeated 3 times. Later
   rounds start from the last model: `--model data/speech/models/<previous> --epochs 2 --lr 2e-5`.

3. Gate: `uv run stt/bench_real.py data/speech/models/<name>` measures the word error rate
   and how often the character name comes out right, on the real test set. The nightly loop also checks
   the Hinglish set. Ship the model only if the real-turn error rate and names are no worse than the live
   model, and the Hinglish error rate is at most 1 point worse.

4. Export and deploy: `uv run stt/export_moonshine.py --model <name>` writes `encoder.onnx`,
   `decoder.onnx` and `tokenizer.json` to `data/speech/onnx/<name>/`. Copy that folder to the server as
   `models/<name>`, point the `models/moon-live` link at it, and restart `talking-bad-edge`.

   `train/stt/loop_stt.py` runs steps 2 to 4 every night on new real turns. Whisper large-v3-turbo
   labels the turns. Your own corrections in `data/speech/human-labels.jsonl` replace Whisper's labels.
   Then the loop fine-tunes, gates and deploys.

### Moonshine Streaming small, the v2 candidate

The v2 model is not live. `train/stt/train_moonshine_v2.py` trains Moonshine Streaming small, with
123M parameters, using the same recipe. The streaming model needs newer packages, so it has its own
environment:

```sh
mkdir -p train/stt/v2 && cd train/stt/v2
uv venv --python 3.12 .venv
uv pip install --python .venv torch --index-url https://download.pytorch.org/whl/cu132
uv pip install --python .venv "moonshine-voice[finetune]" soundfile
.venv/bin/python ../train_moonshine_v2.py --out v2s-run1 --epochs 6     # saves a checkpoint per epoch
```

Score every epoch on the test sets and keep the epoch with the lowest error rate. Then export and
quantize it:

```sh
.venv/bin/python -m moonshine_voice.lora --export --model runs/v2s-run1/ep2 --graphs all \
  --tokenizer-bin <stock model folder>/tokenizer.bin --output-dir export/v2s-run1
git clone --depth 1 https://github.com/moonshine-ai/moonshine.git ../../../../moonshine   # for its scripts
bash ../../../../moonshine/scripts/quantize-streaming-model.sh export/v2s-run1   # needs onnx, onnxruntime, onnx-shrink-ray
```

The edge server cannot run this model yet. It runs v1 through `server/moonshine_onnx.py`. The status and
numbers are in `docs/architecture.md`.

## Brain

The brain is a small LLM. The live stack uses LFM2.5-1.2B. It reads the TV state and the user's line, then
writes one JSON action line and the character's spoken reply. `server/onebrain.py` defines the format.

1. Build the data. A teacher LLM writes whole evenings of TV use, and each one is checked against gold
   labels:

   ```sh
   cd train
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
   Then run `python3 bench/tvbench.py --edge http://<server>:8766 --name one-run1`. The suites are typed
   commands, audio, live clips, memory over an evening, and rude lines. `--oracle` sends the human
   transcripts in place of the audio. This separates speech-to-text errors from brain errors.
   `bench/bench_pc.sh start` runs the same stack on the PC's GPU for faster rounds. The Pi is the final
   gate. Never point a benchmark at the live port.

4. Deploy: copy the Q4_0 GGUF file to the server's `models/brain/`, set `CHAT_MODEL` in `mode-one.env`,
   and run `systemctl --user restart talking-bad-brain talking-bad-edge`.

## Character voices

Two models make each character's voice:

| Where | Model | Job |
|---|---|---|
| NVIDIA GPU | Chatterbox, about 0.5B, clones a voice from a ~10 s clip | The teacher. Speaks the training set for Piper and pre-renders fixed lines. Too big for the Pi. |
| Raspberry Pi CPU | Piper medium, about 63 MB ONNX | The student. Speaks free text (chat replies, web answers) on the Pi in 0.1-0.4 s per sentence. It cannot clone, so each character gets its own Piper voice trained on the teacher's speech. |

### On the GPU computer: set up

```sh
cd train && uv sync                                   # Chatterbox environment (Python 3.11, CUDA 13.2)
git clone https://github.com/OHF-voice/piper1-gpl.git ../../piper1-gpl     # Piper trainer, next to this repo
cd ../../piper1-gpl
uv venv --python 3.12 .venv
uv pip install --python .venv -e '.[train]'
./build_monotonic_align.sh && .venv/bin/python setup.py build_ext --inplace
hf download rhasspy/piper-checkpoints "en/en_US/lessac/medium/epoch=2164-step=1355540.ckpt" \
  --repo-type dataset --local-dir ckpt                # the base voice every character starts from
```

`PIPER_DIR` points at the piper1-gpl folder if it is not next to this repository. Tested with torch 2.11
(CUDA 12.8) and Lightning 2.6 in the Piper environment, on an RTX 5090.

### On the GPU computer: give each character a reference clip

Chatterbox copies the voice and delivery of a clean clip of about 10 s. Put it at
`data/teacher-samples/<character>/reference-<style>.wav`, where `<character>` and `<style>`
(`calm` or `excited`) come from the character's entry in `personas.toml`. Use only recordings you have the
right to use, such as your own voice.

With many clips of one speaker, `train/dataset/` and `cd train && uv run voice/pick_reference.py <character>`
pick the clip that clones best, and `voice/finetune.py` can train a LoRA adapter for better pacing
(`docs/voice-teacher.md`). Neither is needed to start: `voice = { adapter = "base" }` in `personas.toml`
uses the reference clip alone.

### On the GPU computer: train the Piper voice

1. Speak the training set with the teacher: `cd train && uv run voice/make_piper_set.py --n 1200 --persona <name>`.
   It writes `data/piper/<name>/wavs/` and `metadata.csv` from the character's own replies and lines.
2. Drop clips that Whisper cannot read back (Chatterbox sometimes garbles one):
   `uv run voice/clean_set.py <name> --max-cer 0.1`.
3. Train: `voice/train_voice.sh <name> 600`. It fine-tunes from the lessac checkpoint and resumes when
   run again. It writes `data/piper/<name>/<name>.onnx` and `<name>.onnx.json`.
4. Gate: `uv run voice/judge_voice.py <name> ../data/piper/<name>/<name>.onnx` scores how well Whisper
   understands the voice and how close it sounds to the teacher. Give it several checkpoints to pick the
   best one.
5. Listen before it goes live, from the repository root: `python3 train/voice/make_listen_set.py <name>` builds clips and
   `python3 tools/listen_server.py --host 0.0.0.0` serves them as a web page.

### On the Pi: run it

The edge server runs Piper itself with `piper-tts` from `server/requirements-edge.txt`; there is no extra
service. Copy the two files and point the character at them:

```sh
scp data/piper/<name>/<name>.onnx data/piper/<name>/<name>.onnx.json <server>:<stack folder>/voices/
# personas.toml on the server (the path is relative to the server code folder):
#   piper = "../voices/<name>.onnx"
systemctl --user restart talking-bad-edge                      # or restart scripts/serve.sh
```

Check: `curl -s http://<server>:8765/models` lists the voice under `tts`. `scripts/serve.sh check` lists
any voice file that is missing.

## Fixed lines

Short fixed replies, such as "YouTube, coming up.", greetings and jokes, are rendered ahead of time with
the teacher voice on the GPU. They sound better than Piper and play at once on the Pi.

```sh
cd train && uv run voice/render_lines.py --verify    # writes data/voice-cache/<persona>/*.wav and index.json
```

Copy `data/voice-cache/` to the server's `voice-cache/` folder and restart `talking-bad-edge`.
