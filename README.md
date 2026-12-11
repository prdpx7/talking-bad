# tv-voice

A local voice assistant for Android TV / Google TV. It replaces Google Assistant on the
remote's mic button. Speech recognition, commands and speech output run on a small server
on your network (tested on a Raspberry Pi 5). Nothing goes to the cloud.

It also includes a pipeline that builds single-speaker voice datasets from video, for
training custom voices on a GPU.

## How it works

```
remote mic button
  -> TV app (default assistant) records the remote mic, streams 16 kHz PCM over HTTP
  -> server: speech-to-text -> command -> adb on the TV -> text-to-speech
  -> TV app plays the spoken reply
```

Measured on a Sony Bravia (Google TV, Android 12) and a Raspberry Pi 5:

| Step | Time |
|---|---|
| Speech-to-text (Moonshine base, int8) | ~0.36 s |
| Text-to-speech (Piper medium) | ~0.2 s |
| End of speech to reply audio | ~1.5 s |

Server memory: about 570 MB.

## Repository layout

| Path | What it is |
|---|---|
| `android/assistant/` | TV app: assistant session, recording, playback, on-screen bubble |
| `android/remote-audio-probe/` | Test app used to find how the remote mic can be read. See `docs/remote-audio.md` |
| `android/build.sh` | Builds either app with the Android SDK tools only (no Gradle) |
| `server/` | Voice server (Python, Docker) |
| `pipeline/` | Voice dataset pipeline (GPU) |
| `voice/teacher/` | Teacher voice model (Chatterbox): cloning tests, LoRA fine-tuning, evaluation. See `docs/voice-teacher.md` |
| `tools/tv-assistant.sh` | Install the app, set the server, switch the TV's assistant on and off |
| `docs/` | Architecture, findings, pipeline details, roadmap |
| `data/`, `models/` | Generated data and downloaded models. Not tracked by git |

## Setup

Requirements: an Android TV with network debugging enabled, `adb`, a JDK and the Android
SDK (build-tools + one platform) on your computer, Docker on the server machine.

1. Start the server (on the Pi or any Linux machine on the same network):

   ```sh
   cd server
   ./download_models.sh
   docker compose up -d --build
   curl http://localhost:8765/health   # ok
   ```

   The server controls the TV with adb, using `~/.android/adbkey` of the server machine.
   Connect once from that machine (`adb connect TV_IP:5555`) and accept the prompt on the TV.

2. Install the TV app and switch the assistant:

   ```sh
   adb connect TV_IP:5555
   tools/tv-assistant.sh install
   tools/tv-assistant.sh server http://SERVER_IP:8765
   tools/tv-assistant.sh enable
   ```

3. Press the mic button and say "open YouTube" or "volume 20".

To go back to Google Assistant: `tools/tv-assistant.sh restore`.

## Commands

Open an app (Netflix, YouTube, Jellyfin, Prime Video, ...), volume up/down/set, mute,
unmute, pause, play, home, back, turn off the TV. See `server/intents.py`.

## Voice datasets

`pipeline/` turns episodes of a show into per-character datasets (LJSpeech layout):
dialogue separation, word-level transcription, speaker matching by voice embeddings,
energy scoring. See `docs/voice-pipeline.md`.

Only use recordings you have the rights to use, and do not publish voice models or
datasets of real people without their consent.

## Status

Working: TV app, server, commands, dataset pipeline.
In progress: training character voices. See `docs/roadmap.md`.

## License

MIT. Dependencies have their own licenses; `piper-tts` is GPL-3.0.
