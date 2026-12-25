# talking-bad

A local voice assistant for Google TV with characters. It replaces Google Assistant on the remote's mic
button. You talk to a character ("Max, put on something funny"), and it answers in its own voice and
controls the TV. Speech-to-text, the language model and speech output run on a Raspberry Pi 5 on your
network. Training models and voices needs a computer with an NVIDIA GPU.

![The Talking Bad app on the TV: the mic button opens Talking Bad, with Google Assistant as the other choice](docs/images/tv-app.png)

## What it does

- Opens apps, and finds and opens titles in the services you subscribe to, such as Netflix and Prime
  Video.
- Controls volume, playback, navigation and picture settings.
- Answers web questions through your own SearXNG instance.
- Recommends a title in the genre you ask for, from the services you have. "Play it" opens the title
  through Google TV's own title page.
- Makes small talk and remembers the evening. Each character keeps its own conversation.
- Understands English and Hinglish, which mixes Hindi and English.

## How it works

```
remote mic button
  -> TV app (the TV's default assistant): records the remote mic, streams 16 kHz PCM + screen state
  -> edge server on the Pi (server/edge_server.py)
       speech check (Silero VAD) -> speech-to-text (Moonshine, ONNX)
       -> fast parser for clear commands (server/commands.py), else a fine-tuned small LLM
          on llama.cpp that writes the action and the character's reply in one pass
       -> reply audio: a pre-rendered clip in the character's voice, or a small Piper voice
  -> TV app plays the reply as it streams and carries out the actions itself
```

On a Raspberry Pi 5 with 16 GB and a Sony Google TV, the first reply audio starts 0.2 to 0.8 s after
you stop speaking for a parsed command, and 2 to 3 s for a model reply. `docs/architecture.md` has the
design decisions and measurements.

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
| `data/`, `models/` | Your data, recordings and models (gitignored) |

## Quick start

The server runs on a Raspberry Pi 5 or any Linux computer. It needs git, cmake, ninja, a C++ compiler,
[uv](https://docs.astral.sh/uv/) and the Hugging Face CLI (`uv tool install huggingface_hub`).

```sh
git clone https://github.com/prdpx7/talking-bad.git && cd talking-bad
scripts/serve.sh setup        # Python venv and a CPU build of llama.cpp, about 10 min on a Pi 5
scripts/download.sh           # models from Hugging Face
scripts/serve.sh              # edge server on port 8765, telemetry on port 8770
```

To install the TV app, turn on network debugging on the TV. You need adb and the Android SDK build tools.

```sh
adb connect <tv-address>:5555
android/build.sh assistant
tools/tv-assistant.sh install
tools/tv-assistant.sh server http://<server-address>:8765
tools/tv-assistant.sh enable
```

Press the mic button and say "Max, open YouTube". The telemetry page is at
`http://<server-address>:8770`, described in `docs/telemetry.md`.

![Telemetry page with demo turns](docs/images/telemetry-overview.png)

`scripts/download.sh` gets these models:

| Part | Source | Notes |
|---|---|---|
| Brain | Hugging Face `prdpx7/talking-bad`, folder `brain/` | LFM2.5-1.2B fine-tune, Q4_0 for the Pi. Trained with the breaking-bad pack. |
| Speech-to-text | Hugging Face `prdpx7/talking-bad`, folder `stt/` | Stock Moonshine base in ONNX. English only until you fine-tune it on your turns. |
| Voices | Hugging Face `rhasspy/piper-voices` | One stock English voice for every character. No character voices are published. `tts/` in `prdpx7/talking-bad` has the steps to train your own. |
| Speech check | Silero VAD v6.2.1 from GitHub | |

Characters are defined in `data/personas.toml`. Start from `server/personas.example.toml` or from a pack
in `characters/`. To run the server as systemd services that start on boot, follow `docs/setup.md`.

## Make it yours

| Goal | Guide |
|---|---|
| Better recognition of your voices, names and Hinglish | `docs/improve.md`. You record a test set. A nightly job fine-tunes speech-to-text on your real turns and deploys the new model only if it scores better. |
| Character voices | `docs/training.md`, "Character voices" |
| New characters or actions for the brain | `docs/training.md`, "Brain" |
| Measure a change | `bench/tvbench.py` against a test server: typed, audio, live clips, memory |

## Documentation

| Doc | What it covers |
|---|---|
| `docs/setup.md` | Installing the server, models, characters and TV app, and troubleshooting. |
| `docs/training.md` | Training speech-to-text, the brain and the voices, the quality gates and deployment. |
| `docs/improve.md` | Improving the models with real use: test sets, the nightly speech-to-text loop and finding failed turns. |
| `docs/telemetry.md` | The telemetry page. |
| `docs/architecture.md` | Design decisions and measured numbers. |
| `docs/explainer.html` | A long explainer of the ideas behind each part and how the project developed. |
| `docs/remote-audio.md` | How the remote's mic audio reaches the app. |
| `AGENTS.md` | Rules and commands for coding agents. |

## Privacy

Speech, recordings and turn logs stay on your network, in the server's `TURN_LOG` folder. Three things
leave the server. Title lookups send the title text to JustWatch. Web questions go to your SearXNG
instance. Opening a title uses Google TV's own search on the TV.

## Voices

Use only recordings you have the rights to use. Do not publish voice models or datasets of real people or
copyrighted characters without permission. The repository and the Hugging Face repo contain no voices,
recordings or show material. The character packs are fan-made text: names, persona prompts and lines
written for this project. They are not affiliated with or endorsed by the shows' rights holders.

## License

The code is MIT. Dependencies have their own licenses, and `piper-tts` is GPL-3.0. The brain model is
under the LFM Open License v1.0, and the speech-to-text model is MIT.
