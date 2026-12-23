# AGENTS.md

Instructions for coding agents working in this repository.

## Project

Local voice assistant for Android TV. Four parts:

- `android/assistant/`: TV app. Java, no Gradle. Built by `android/build.sh`.
- `server/`: voice server. Python 3.12, Docker. Speech-to-text, commands, text-to-speech.
- `pipeline/`: GPU pipeline that builds per-character voice datasets. Python 3.12, uv, CUDA 12.8.
- `voice/teacher/`: teacher voice model (Chatterbox). Python 3.11, uv, CUDA 13.2.

If `data/STATUS.md` exists, read it first: it has the current state of local work.
Then read `docs/architecture.md` (how it works and why). `docs/setup.md` installs the stack,
`docs/training.md` trains each model and `docs/telemetry.md` explains the dashboard. `docs/remote-audio.md` explains how
the remote mic works; `docs/roadmap.md` lists what is planned.

Docs layout:
- `docs/architecture.md`: the built system and its decisions. Update it when a decision changes.
- `docs/specs/`: one file per planned piece of work (goal, design, test, status). Write the spec
  before building; move what is built into `architecture.md`.

## Commands

```sh
android/build.sh assistant                         # build the TV app
python3 server/tests/test_intents.py               # server intent tests (no dependencies)
pipeline/run.sh label_speakers.py --dry-run        # pipeline scripts always go through run.sh
cd server && ./download_models.sh && docker compose up -d --build
tools/tv-assistant.sh status                       # TV assistant settings over adb
python3 tools/review_server.py --host HOST         # web page to listen to and mark voice clips
cd voice/teacher && uv run live_server.py          # GPU voice server: Whisper + small LLM + character voices
cd voice/teacher && uv run eval_brain.py           # score the brain LLM on data/brain/gold.tsv (--no-rules, --no-examples)
cd voice/teacher && uv run distill_brain.py --n N  # build brain training rows (big LLM + template gold labels)
cd voice/teacher && uv run build_brain_set.py FILES  # merge training files into data/brain/train.jsonl
UNSLOTH_PY train_brain.py --model HF_ID --out NAME # fine-tune a small brain LLM (Unsloth env), exports GGUF
```


Run the intent tests after any change to `server/intents.py`. Build the app after any
change under `android/`.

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
  `pipeline/characters.example.toml`) and no long quotes from a show. Character packs in
  `characters/` hold only text written for this project (names, persona prompts, lines, jokes) and
  say they are fan-made and not affiliated with the rights holders.

## Working with a real TV

- Change the TV's assistant only with `tools/tv-assistant.sh`. It saves the original
  settings before `enable`.
- Run `tools/tv-assistant.sh restore` if you leave the TV in a test state.
- Check `adb devices` before running adb commands; the TV's DHCP address can change.
