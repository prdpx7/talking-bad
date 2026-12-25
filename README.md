# talking-bad

A local voice assistant for Google TV with characters. It replaces Google Assistant on the remote's mic
button: you talk to a character ("Max, put on something funny"), it answers in its own voice and works
the TV for you. Speech recognition, the language model and speech output run on a Raspberry Pi 5 on your
network. A PC with a GPU is only needed to train models and voices.

![The Talking Bad app on the TV: the mic button opens Talking Bad, with Google Assistant as the other choice](docs/images/tv-app.png)

## What it does

- Opens apps, searches and opens titles in the service you pay for (Netflix, Prime Video, ...), volume,
  playback, navigation, picture settings, and web questions through your own SearXNG.
- Recommends titles: asks what you are in the mood for, then picks one of that genre that your services
  carry. "Play it" opens it through Google TV's own title page, step by step on screen.
- Small talk, jokes and memory of the evening, in character. Each character keeps its own conversation.
- Hinglish (Hindi and English mixed) as well as English.

## How it works

```
remote mic button
  -> TV app (the TV's default assistant): records the remote mic, streams 16 kHz PCM + screen state
  -> edge server on the Pi (server/edge_server.py)
       speech check (Silero VAD) -> speech-to-text (Moonshine, fine-tuned, ONNX)
       -> fast parser for clear commands (server/commands.py), else a fine-tuned small LLM
          on llama.cpp that writes the action and the character's reply in one pass
       -> reply audio: a pre-rendered clip in the character's voice, or a small Piper voice
  -> TV app plays the reply as it streams and carries out the actions itself
```

Measured on a Raspberry Pi 5 (16 GB) with a Sony Google TV: first audio about 0.2-0.8 s for a parsed
command and about 2-3 s for a model reply. Details, decisions and numbers: `docs/architecture.md`.

## Repository layout

| Path | What it is |
|---|---|
| `android/assistant/` | TV app: assistant session, remote mic, streamed playback, actions (accessibility service for title pages and pickers) |
| `android/remote-audio-probe/` | Test app used to find how the remote mic can be read. See `docs/remote-audio.md` |
| `android/build.sh` | Builds the app with the Android SDK tools only (no Gradle) |
| `server/` | Edge server, fast parser, one-model brain client, title lookup, telemetry dashboard, tests |
| `server/deploy/` | systemd user units and the mode switch for a server that starts on boot |
| `server/personas.example.toml` | Example characters (Max and Ada): copy to `data/personas.toml` and edit |
| `characters/` | Character packs. `breaking-bad/`: the Jesse, Walter, Heisenberg and Saul pack used at home (text only, no voices) |
| `scripts/` | `download.sh` gets the models from Hugging Face; `serve.sh` runs the whole stack on one computer |
| `train/stt/` | Speech-to-text: data builders, Moonshine fine-tune, gate, ONNX export, the nightly loop step |
| `train/brain/` | The brain: teacher-written evenings, label checks, the LoRA fine-tune and GGUF export |
| `train/voice/` | Character voices: Chatterbox teacher voices, Piper training, voice judge, pre-rendered lines |
| `train/dataset/` | Builds per-speaker voice datasets from recordings you have the rights to use |
| `loop/` | Learning from real use: the nightly speech-to-text loop and the failed-turn miner. See `docs/improve.md` |
| `bench/` | Benchmarks: typed, audio, live clips, memory, replay of recorded evenings, blind character pairs |
| `tools/` | TV setup over adb, the listen page for approving audio, recording prompts |
| `docs/` | Setup, training, the improve loop, telemetry, architecture. `docs/explainer.html` explains the whole system |
| `archive/prototype/` | The first prototype (adb from the server, sherpa-onnx). Kept for reference, not tested |
| `data/`, `models/` | Your data, recordings and models. Never tracked by git |

## Quick start

On a Raspberry Pi 5 or any Linux computer, with [uv](https://docs.astral.sh/uv/) and the Hugging Face CLI
(`uv tool install huggingface_hub`):

```sh
git clone https://github.com/prdpx7/talking-bad.git && cd talking-bad
scripts/serve.sh setup        # Python environment for the server, CPU build of llama-server (~10 min on a Pi 5)
scripts/download.sh           # brain, speech-to-text, speech check and a stock voice from Hugging Face
scripts/serve.sh              # edge server :8765, telemetry :8770; Ctrl-C stops all
```

Then install the TV app (Android SDK build tools and adb on any computer):

```sh
adb connect <tv-address>:5555
android/build.sh assistant
tools/tv-assistant.sh install
tools/tv-assistant.sh server http://<server-address>:8765
tools/tv-assistant.sh enable          # to undo: tools/tv-assistant.sh restore
```

Press the remote's mic button and talk to Max or Ada. Open `http://<server-address>:8770` for the
telemetry page (`docs/telemetry.md`).

![Telemetry page with demo turns](docs/images/telemetry-overview.png)

The models on Hugging Face:

| Part | Repository | Notes |
|---|---|---|
| Brain | `prdpx7/talking-bad-brain-lfm2.5-1.2b-gguf` | LFM2.5-1.2B fine-tune, Q4_0 for the Pi. Trained with the breaking-bad pack. |
| Speech-to-text | `prdpx7/talking-bad-stt-moonshine-base-onnx` | Stock Moonshine base in ONNX. English only until you fine-tune it on your turns. |
| Speech check | Silero VAD (GitHub) | |
| Voices | `rhasspy/piper-voices` | A stock English voice for every character until you train your own. |

To use your own characters, run `cp server/personas.example.toml data/personas.toml` and edit it, or start
from a pack in `characters/`. For a server that starts on boot, follow `docs/setup.md` (systemd units).

## Make it yours

| Goal | Guide |
|---|---|
| Better recognition of your voices, names and Hinglish | `docs/improve.md`: record a test set, then the nightly loop fine-tunes on your real turns and keeps a model only when it wins |
| Character voices | `docs/training.md`, "Character voices": a teacher voice, a Piper voice for the Pi, a judge |
| New characters or actions for the brain | `docs/training.md`, "Brain" |
| Measure a change | `bench/tvbench.py` against a test server: typed, audio, live clips, memory |

## Documentation

| Doc | What it covers |
|---|---|
| `docs/setup.md` | The server, models, characters and TV app, with checks and troubleshooting. |
| `docs/training.md` | How to train speech-to-text, the brain, the voices and the fixed lines, with the gates and deploy steps. |
| `docs/improve.md` | How the assistant learns from real use: test sets, the nightly speech-to-text loop, failed-turn mining. |
| `docs/telemetry.md` | The telemetry page, with screenshots. |
| `docs/architecture.md` | How the system works, each decision and the measured numbers. |
| `docs/explainer.html` | A long explainer. It covers the ideas behind each part and the progress since the first day. |
| `docs/remote-audio.md` | How the remote's mic reaches the assistant app. |
| `AGENTS.md` | Rules and commands for coding agents that work in this repository. |

## Privacy

Turns are handled on your network. Outside calls: title lookups send the title text to the JustWatch
catalogue, web questions go to your own SearXNG, and opening a title uses Google TV's search on the TV.
Recordings and turn logs stay in the server's `TURN_LOG` folder.

## Voices

Only use recordings you have the rights to use, and do not publish voice models or datasets of real
people or copyrighted characters without permission. The repository ships no voices, recordings or show
material. The character packs are fan-made text (names, persona prompts and lines written for this
project); they are not affiliated with or endorsed by the shows' rights holders.

## License

MIT. Dependencies have their own licenses; `piper-tts` is GPL-3.0.
