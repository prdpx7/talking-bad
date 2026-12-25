# AGENTS.md

Instructions for coding agents working in this repository.

## Project

Local voice assistant for Google TV with characters. Parts:

- `android/assistant/`: TV app. Java, no Gradle. Built by `android/build.sh`.
- `server/`: edge server on the Pi (speech check, speech-to-text, parser, brain client, voices) and the
  telemetry page. Python 3.12, standard library plus `server/requirements-edge.txt`.
- `scripts/`: `download.sh` (models from Hugging Face) and `serve.sh` (the whole stack on one computer).
- `train/`: one uv project (Python 3.11, CUDA) for `train/brain/`, `train/stt/` and `train/voice/`.
  Run scripts from `train/`: `cd train && uv run brain/make_evenings.py`. `train/dataset/` is its own uv
  project (CUDA 12.8), run through `train/dataset/run.sh`. The brain fine-tune runs in an Unsloth install.
- `loop/`: the nightly speech-to-text loop and the failed-turn miner.
- `bench/`: benchmarks against a test edge server.

If `data/STATUS.md` exists, read it first: it has the current state of local work.
Then read `docs/architecture.md` (how it works and why). `docs/setup.md` installs the stack,
`docs/training.md` trains each model, `docs/improve.md` explains the loops and `docs/telemetry.md` the
dashboard. `docs/remote-audio.md` explains how the remote mic works; `docs/roadmap.md` lists what is planned.

Docs layout:
- `docs/architecture.md`: the built system and its decisions. Update it when a decision changes.
- `docs/specs/`: one file per planned piece of work (goal, design, test, status). Write the spec
  before building; move what is built into `architecture.md`.

## Commands

```sh
for t in server/tests/test_*.py; do python3 $t; done   # server tests (no dependencies)
android/build.sh assistant                         # build the TV app
scripts/download.sh && scripts/serve.sh            # run the stack on this computer
tools/tv-assistant.sh status                       # TV assistant settings over adb
python3 bench/tvbench.py --edge http://HOST:8766 --name RUN   # benchmark a test server (TEST_HOOKS=1)
cd train && uv run brain/make_evenings.py --n N    # brain training data from a teacher LLM on :8800
UNSLOTH_PY brain/train_onebrain.py --model HF_ID --out NAME   # brain fine-tune (from train/), exports GGUF
cd train && uv run stt/train_moonshine.py --model UsefulSensors/moonshine-base --out NAME   # speech-to-text fine-tune
loop/nightly.sh                                    # one run of the speech-to-text loop
python3 tools/listen_server.py --host 0.0.0.0      # listen page for approving audio
```

Run the server tests after any change under `server/`. Build the app after any change under `android/`.

## Rules

- Never commit `data/`, `models/`, `server/models/`, audio, video, model weights or APKs.
  They are in `.gitignore`; keep it that way.
- No personal details in tracked files: no LAN IPs, home directory paths, user names, keys
  or tokens. Use placeholders (`TV_IP`, `SERVER_IP`) and environment variables.
- Voice may only trigger fixed actions. Never build a shell command or an agent prompt from
  transcribed text.
- No AI attribution anywhere: no `Co-Authored-By` trailers, no "generated with" lines in
  commits, PRs or files.
- Write docs and comments in simple technical English. Short sentences, no filler.
- Keep the Android app free of third-party libraries and Gradle.
- Pipeline scripts must be safe to re-run: skip finished work, never delete source media.
- Run only one GPU separation process at a time.
- No show material in git: no episode audio or video, voice models, voice datasets, speaker anchors
  (`data/characters.toml`, not tracked; the pipeline's tracked example is
  `train/dataset/characters.example.toml`) and no long quotes from a show. Character packs in
  `characters/` hold only text written for this project (names, persona prompts, lines, jokes) and
  say they are fan-made and not affiliated with the rights holders.

## Working with a real TV

- Change the TV's assistant only with `tools/tv-assistant.sh`. It saves the original
  settings before `enable`.
- Run `tools/tv-assistant.sh restore` if you leave the TV in a test state.
- Check `adb devices` before running adb commands; the TV's DHCP address can change.
