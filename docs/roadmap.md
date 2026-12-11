# Roadmap

## Goal

Control the TV by voice the way a keyboard controls a computer: any request, handled with
intelligence, in a character's voice and personality. Everything runs on a Raspberry Pi 5
within 8 GB of RAM. Training happens on one RTX 5090.

Later: the same assistant for common tasks on other devices (phone, Linux desktop,
browser, smart home). The TV is the first device adapter, not a special case.

## Design

```
speech -> text -> [rules] --match--> act at once
                     | no match
                     v
               [agent model on the Pi]  <- screen state from the TV
                     | JSON: plan of tool calls + reply in character
                     v
               run tools -> check screen -> re-plan if needed
                     |
                     v
               reply in the character's voice
```

### Rules first

Simple commands ("volume 20", "open Netflix") stay on the rule path: no model, instant.

### Agent model on the Pi: specialized, not general

This is not general intelligence. The model only needs to know one TV, its remote, about
15 apps with known screen layouts, about 10 tools, a few hundred kinds of request, and the
user's own language mix and library. A model trained only on that can be much smaller than
a general model and more reliable at this job. So:

1. **Distillation.** A large model on the 5090 (Qwen 35B-A3B class) writes thousands of
   training examples: request + screen state -> plan + reply in character. The examples
   come from real screen states recorded on the TV.
2. **Fine-tune** a small model (1-4B) with LoRA on those examples.
3. **Run** it on the Pi with llama.cpp, 4-bit, with JSON output forced by a grammar so a
   small model cannot produce invalid tool calls.

Speed rules for the Pi:
- One model call returns the whole plan, not one call per step. Re-plan only when the
  screen check fails.
- The long system prompt stays fixed, so llama.cpp reuses its cache; each request only
  processes the new tokens (request + compact screen state).
- The reply text is part of the same JSON output: personality costs no extra call.

Pick the base model by measurement, starting from the smallest: Qwen3 0.6B, Gemma 3 1B,
Qwen3 1.7B, then 3-4B only if the smaller ones fail the test set after fine-tuning. Measure
task success on a fixed test set of requests, tokens per second and prompt time on the Pi,
and peak RAM. Smaller means faster replies, so take the smallest model that passes.

The test set and training data come from real use: record each request, the screen state
and what the right actions were. The model gets better at this TV and this user over time.

### Eyes: screen state

- Current app and activity (`dumpsys activity`).
- What is playing: title, app, state (`dumpsys media_session`).
- On-screen text and focus: the assist structure Android gives the assistant app, and an
  accessibility service in the TV app.
- Media library: the Jellyfin API, for "play season 2 episode 5".

### Device adapters

The agent sees one common tool set. Each device implements it in an adapter:

| Adapter | Hands | Eyes |
|---|---|---|
| Android TV (first) | adb keys, typing, intents | assist data, media session |
| Android phone | adb, accessibility service | accessibility tree |
| Linux desktop | keyboard and mouse (ydotool), shell, app launch | window list, AT-SPI tree |
| Browser | Chrome DevTools Protocol | page structure |
| Smart home | Home Assistant API | device states |

Common tools: `key`, `type_text`, `click(target)`, `open`, `search`, `read_screen`, plus
device-specific ones. The model stays specialized (operating devices), and training data
grows per adapter instead of adding models.

### Hands: tools (TV adapter)

`key` (D-pad, back, home, media keys, with repeat), `type_text`, `open_app`, `search`
(in-app search links for YouTube, Netflix, Prime), `click` (on-screen item by text, through
accessibility), `volume`, `power`, `jellyfin_play`.

### Personality

- One persona per character: a short description plus example lines taken from the
  character's transcribed dataset.
- The agent model writes the reply in character as part of its plan, with a style tag that
  fits the content: `{"say": "...", "style": "calm" | "normal" | "excited"}`.
- A later LoRA on the character's own lines can sharpen the style.
- Real catchphrase clips from the dataset, played as-is.
- Switch by voice: "switch to <name>", or start a command with a name ("NAME! play ...").
  The choice persists until changed. The default persona is a setting.
- Aliases pick a tone as well as a character: one character can have a calm name and a
  menacing alter-ego name, each mapped to a voice style (`aliases` in `characters.toml`).

### Reading the user's mood

The reply should match how the user talks: short and calm when they are frustrated,
banter when they are friendly, hype when they are excited.

Signals, all cheap on the Pi:
- Words: the transcript itself (swearing, "again?", "come on", "yaar", "kya bakwas").
- Voice: loudness, speech rate and pitch range of the user's audio, the same features
  `score_style.py` computes, compared to that user's own baseline.
- History: the same command repeated, a failed action, a quick "no" or "back" right after
  a reply. These are strong frustration signals.

The server turns these into a short tag in the agent's input, for example
`[user: loud, fast, repeated]`. The agent outputs a mood for its reply as well:

`{"say": "...", "style": "calm" | "normal" | "excited", "tone": "banter" | "sorry" | "focused" | "hype"}`

- Frustrated user: fix first, talk second. Short reply, no jokes, own the mistake.
- Friendly user: banter in character, a catchphrase now and then.
- Excited user: match the energy.
- Neutral: short and useful.

Training data for this comes from the distillation set: each example has a user line, its
mood tag and the in-character reply. A small speech emotion model (emotion2vec class) is an
option only if the cheap signals are not enough.

### Voice

Each character has several speaking styles (calm, excited, cold), chosen per reply by the
agent's style tag or fixed by the alias the user called.

- Style buckets come from the energy score in `style.csv`; no manual labels.
- The teacher picks a calm or energetic reference clip and the exaggeration setting per style.
- The Pi model is trained with the style as a conditioning input (in Piper: one "speaker"
  per style), so one model per character covers all styles.

Teacher model (Chatterbox) on the 5090 creates audio in the character's voice and style.
The student model for the Pi is chosen by measurement: fine-tuned Piper, Pocket TTS or
NeuTTS. Metrics: time to first audio, RAM, voice similarity to real clips (ECAPA), word
error rate. Fixed replies are pre-rendered by the teacher.

### Wake word (no button)

Android's hotword API is for privileged apps only, so the app listens itself:
- The TV app, as the default assistant, records the built-in mic in a foreground service and
  streams 16 kHz audio to the server (about 32 KB/s, LAN only).
- The server runs a small wake-word model (openWakeWord class) on the stream. A match starts
  a turn, exactly like a button press.
- Wake words are the character names ("hey NAME", "NAME", "yo NAME"), so the
  wake word also picks persona and tone. Models are trained from synthetic speech on the GPU.
- While media plays, the TV app tells the server, which then needs a stricter match (the
  show itself says these names).
- First check: the built-in mic level. An early test read very low (peak 201 of 32767);
  test again with Google's hotword off and with gain. If unusable, the remote stays the trigger.

### Languages

Speech-to-text must handle English, Hindi and Hinglish, with Hinglish written in Roman
script. Candidates: lipi-hn, whisper-tiny-hinglish, a fine-tune on recorded commands.
Replies are spoken in English only: zero-shot Hindi and Hinglish in the character voices
sounded wrong in a listening test (2026-12-11), so the voices stay English.

### RAM budget on the Pi

| Part | Planned |
|---|---|
| Speech-to-text | 0.3 GB |
| Agent model (0.6-4B, 4-bit) | 0.5-3 GB |
| Voice model(s) | up to 1 GB |
| Server, adb | 0.2 GB |
| Total | under 5 GB |

## Order of work

1. Datasets for three characters (running).
2. Tools and screen state on the TV; record real screen states.
3. Benchmark small models on the Pi; pick the base.
4. Distillation data on the 5090; LoRA fine-tune; agent loop on the Pi.
5. Character voices: teacher, then student.
6. Hinglish speech-to-text.

## Done

- TV app replaces Google Assistant on the mic button.
- Voice server on the Pi: speech-to-text, rule commands, Piper placeholder voice.
- Dataset pipeline: separation, transcription, speaker labeling, style scoring.
