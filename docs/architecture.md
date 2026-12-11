# Architecture

## Components

```
Sony remote ──BLE──> Google remote service (on the TV)
                          │ launches the default assistant
                          ▼
                    TV app (dev.tvvoice.assistant)
                          │ HTTP POST /voice, chunked 16 kHz PCM
                          ▼
         ┌────────────────┴─────────────────┐
         ▼                                  ▼
  GPU voice server (PC)              Light voice server (Pi, Docker)
  voice/teacher/live_server.py       server/
  ├─ speech-to-text: Whisper         ├─ speech-to-text: Moonshine base
  │  large-v3-turbo + vocabulary     ├─ intent: rules (server/intents.py)
  │  hint                            └─ text-to-speech: Piper
  ├─ brain: rules, then an LLM on
  │  llama-server that picks one
  │  tool action and writes the reply
  ├─ web search: SearXNG (JSON API)
  ├─ action: adb shell on the TV
  └─ text-to-speech: Chatterbox with
     per-character LoRA adapters
                          │ WAV + X-Transcript / X-Reply headers
                          ▼
                    TV app plays the reply
```

The TV app talks to one server, set with `tools/tv-assistant.sh server URL`. The GPU server
is the main path while the models are developed. The Pi server is the small fallback. The
target is the GPU server's behavior on Pi or phone hardware, with distilled models (see
`docs/specs/`).

## TV app

- Registered as the TV's default assistant: a `VoiceInteractionService` set through the
  secure settings `assistant`, `voice_interaction_service` and `voice_recognition_service`.
- Google's assistant app (`com.google.android.katniss`) is disabled while ours is enabled. Its
  hotword listener otherwise holds the built-in mic and stalls our recording. Disabling it clears
  the assistant settings, so `tools/tv-assistant.sh enable` disables it first, then sets ours.
  `restore` enables it again.
- The mic button starts an assistant session. The app records with `AudioRecord`, source
  `VOICE_RECOGNITION`, 16 kHz mono 16-bit. Google's remote service registers its audio route
  only after it sees a recording start, so the first recording of a press lands on the built-in
  mic. The app checks the routed device and restarts the recording until it is
  `TYPE_REMOTE_SUBMIX` (up to 8 tries, about 150 ms apart). Details: `remote-audio.md`.
- End of speech is detected on the TV: a frame is speech if its RMS is above 350; the turn
  ends after 0.8 s of silence after speech, 5 s without speech, or 10 s in total.
- Audio is streamed while the user speaks (chunked HTTP).
- The reply is shown in a small pill at the bottom of the screen and played with `AudioTrack`
  while holding transient audio focus, so other audio ducks.
- Hands-free listening on the built-in mic exists but is off by default: together with
  Google's listener it hung the TV's audio driver.

## GPU voice server

- One Python process, `ThreadingHTTPServer`, one turn at a time. Models stay loaded.
- Speech-to-text: Whisper large-v3-turbo, language English, with a prompt of persona names,
  app names and common Hindi command words. The prompt keeps romanized Hindi ("kam kar")
  instead of English sound-alikes ("come car"). Phrases Whisper invents on silence
  ("Thank you.") are dropped. Every command's audio and transcript is saved under `data/clips/`
  for fine-tuning.
- Persona: the earliest persona name anywhere in the sentence; without a name, the last one
  named. "default" plus a name sets the default.
- Brain, in order:
  1. Rules for unambiguous commands: search phrases ("search X in hotstar"; the app named, else
     the app on screen, else YouTube), "open X", short focus moves.
  2. The LLM, with JSON-schema output `{action, app, level, query, say}`. The prompt lists the
     enabled tool groups (`TOOLS` in `live_server.py`), installed apps, the screen, the volume
     and a recap of the last 12 turns of any persona. Each persona keeps its own chat history.
- Spoken reply: TV actions use prepared persona lines (never the user's words); chat uses the
  LLM's sentence if it is plain English. Catchphrases are rate-limited.
- Web search: the `web_search` action queries SearXNG, then a second LLM call writes a short
  in-character answer from the top results.
- Actions run over adb in a thread while text-to-speech runs. In-app search: YouTube by link;
  JioHotstar by its search link plus typing into the search box (found with `uiautomator dump`);
  other apps by finding a Search button.
- Text-to-speech: Chatterbox, per-persona adapter and style settings (`data/personas.toml`).

## Tools

The LLM may only choose actions from the tool groups listed in its prompt. A group is a set
of actions plus one prompt line. Groups: TV (apps, search, volume, nav, playback, web) and
home (lights, ac, fan, timer, tv_picture, media, computer). Config `tools` selects the groups.

The brain is trained on random tool lists, including rows where the needed group is missing
and the right answer is "I can't do that yet". So a new device is a new group plus config,
not a new model.

Voice may only trigger fixed actions. No action builds a shell command from transcribed text.
Actions on other machines (for example the computer group) are fixed scripts.

## Light server (Pi)

- One Python process. The TV address is taken from the request.
- Measured on a Raspberry Pi 5: speech-to-text 0.36 s, text-to-speech 0.2 s, about 570 MB RSS.

## Footprint (GPU server, measured)

| Part | GPU memory | Time per turn |
|---|---|---|
| Whisper large-v3-turbo | about 2 GB | 0.05 s |
| Qwen3.5-4B Q8 on llama-server | 5.4 GB | 0.1-0.5 s |
| Chatterbox + 3 adapters | about 10 GB | 0.5-0.7 s |

## Choices and rejected options

| Option | Result |
|---|---|
| Catch the mic key with an accessibility service | Not possible. The key never reaches the Android input system. |
| Read the remote's direct audio pipe (`AUDIO_STREAM_KEY`) | Only sent when the assistant is Google's own package. |
| Hotword APIs (`AlwaysOnHotwordDetector`) | Need system permissions; a sideloaded app cannot use them. |
| TV built-in far-field mic | About 40 dB quieter than the remote. Hands-free on it hung the audio driver. |
| Keyword spotting (sherpa-onnx KWS) for wake words | Worked on clean speech, missed real speech at the TV mic level. |
| Whisper base.en on the Pi (faster-whisper) | 2.2 s per command: it always encodes a 30 s window. |
| Moonshine tiny | 0.2 s, but too many recognition errors. |
| Whisper forced to English without a prompt | Maps Hindi words to English sound-alikes. The vocabulary prompt fixes most. |
| Whisper in Hindi mode | Writes Devanagari and loops on English sentences. |
| vLLM for the LLM | Rejected: llama-server is smaller and enough for one user. |
| Untuned Qwen3.5-0.8B as the brain | 55% on the test set; too weak without fine-tuning. |
| Shared chat history across personas | Small models copied one persona's lines into another's replies. |
| WebSocket / WebRTC | Chunked HTTP needs no extra library in a Gradle-free app. |
