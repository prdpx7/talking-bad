# talking-bad

A local voice assistant for Google TV with characters. It replaces Google Assistant on the remote's mic
button: you talk to a character ("Max, put on something funny"), it answers in its own voice and works
the TV for you. Speech recognition, the language model and speech output run on a Raspberry Pi 5 on your
network. A PC with a GPU is only needed to train models and voices.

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
| `server/pi/` | systemd user units and the mode switch for the Pi stack |
| `server/personas.example.toml` | Example characters: copy to `data/personas.toml` and edit |
| `characters/` | Character packs. `breaking-bad/`: the Jesse, Walter, Heisenberg and Saul pack used at home (text only, no voices) |
| `voice/speech/` | Speech-to-text fine-tuning loop on real use |
| `voice/teacher/` | Teacher models: voice cloning (Chatterbox), brain and chat distillation, line pre-rendering |
| `voice/piper/` | Small CPU character voices (Piper) trained from the teacher |
| `pipeline/` | Builds per-speaker voice datasets from video |
| `tools/` | TV setup over adb, benchmarks, session replay, the listen page for approving audio |
| `docs/` | Architecture, specs, voice pipeline, remote audio findings, roadmap. `docs/explainer.html` explains the whole system, the progress since day one and how to fine-tune each model |
| `data/`, `models/` | Your data, recordings and models. Never tracked by git |

## Setup

You need: a Google TV or Android TV with network debugging on, a Raspberry Pi 5 (or any Linux box) on the
same network, `adb`, a JDK and the Android SDK (build-tools and one platform) on your computer.

1. Characters: `cp server/personas.example.toml data/personas.toml` and edit names, lines and voices, or
   start from a pack in `characters/`.
2. Models: the server needs a speech-to-text model (Moonshine ONNX), a GGUF model for llama.cpp, a speech
   check model (Silero VAD) and Piper voices. None are in the repo. `voice/` holds the scripts that train
   ours; `docs/architecture.md` lists what each part expects.
3. Pi stack: copy `server/` to the Pi, create a venv with `server/requirements.txt`, and install the units
   from `server/pi/` (see `server/pi/README.md`; paths assume `~/homelab/tv-voice-edge`, change them to
   yours).
4. TV app:

   ```sh
   adb connect <tv-address>:5555
   android/build.sh assistant
   tools/tv-assistant.sh install
   tools/tv-assistant.sh server http://<pi-address>:8765
   tools/tv-assistant.sh enable
   ```

   `enable` makes the app the TV's assistant and turns on its accessibility service (it presses the
   service on Google TV title pages). To go back to Google Assistant: `tools/tv-assistant.sh restore`.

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
