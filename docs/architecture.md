# Architecture

## Components

```
Sony remote ──BLE──> Google remote service (on the TV)
                          │ launches the default assistant
                          ▼
                    TV app (dev.tvvoice.assistant)
                          │ POST /v2/voice: chunked 16 kHz PCM + X-TV-State (apps, screen,
                          │ volume, what is playing)
                          ▼
              Edge server on a Raspberry Pi 5 (server/edge_server.py)
              ├─ speech-to-text: Moonshine, fine-tuned (ONNX)
              ├─ persona: a character name anywhere in the sentence, else the default
              ├─ fast parser (server/commands.py): clear commands, no model
              ├─ brain: fine-tuned LLM on llama-server picks one action
              ├─ chat: instruct LLM on llama-server, one memory slot per character
              ├─ title lookup, web search (SearXNG)
              └─ text-to-speech: Piper character voices, or pre-rendered lines
                          │ NDJSON: first line = actions + first sentence as WAV,
                          │ then one line per further sentence
                          ▼
                    TV app runs the actions and plays each sentence as it arrives
```

Everything that serves a turn runs on the Pi. The PC with the GPU only trains and builds:
speech-to-text fine-tunes, brain and chat students, character voices, training data. The app
talks to one server, set with `tools/tv-assistant.sh server URL`.

## TV app

- Registered as the TV's default assistant: a `VoiceInteractionService` set through the
  secure settings `assistant`, `voice_interaction_service` and `voice_recognition_service`, and
  holder of the `ASSISTANT` role, so a TV restart does not hand the assistant back to Google.
- Google's assistant app (`com.google.android.katniss`) stays installed, but its hotword mic
  access is blocked while ours is enabled: its listener otherwise holds the built-in mic and
  stalls our recording. The settings screen can hand the mic button to Google.
- The mic button starts an assistant session. The app records with `AudioRecord`, source
  `VOICE_RECOGNITION`, 16 kHz mono 16-bit. Google's remote service registers its audio route
  only after it sees a recording start, so the first recording of a press lands on the built-in
  mic. The app checks the routed device and restarts the recording until it is
  `TYPE_REMOTE_SUBMIX`. Details: `remote-audio.md`.
- Recording starts at the press. Connecting to the server and reading the TV's state run beside it, and the
  audio waits in a buffer until the connection is open. The pill says "One sec…" until the remote's mic
  is live, then "Listening…": on Netflix the mic took ~1.5-2 s after the press on 18 Dec, and words said
  before it were lost. TV audio is quieted (audio focus) at that moment, not before.
- End of speech is detected on the TV (RMS threshold, adaptive noise floor, 8 s cap). TV audio
  ducks while the reply plays.
- Audio is streamed while the user speaks (chunked HTTP). The reply streams back as NDJSON
  (`docs/specs/app-actions.md`): actions and the first sentence first, then each further
  sentence, played as it arrives.
- The app runs the actions itself (`Actions.java`), with no adb:

| Action | How |
|---|---|
| `open_app`, `open_url` | launcher intents; a title link, then "Who's watching?" passed by pressing the focused profile |
| `play_title` | an app's title intent with the title as `SearchManager.QUERY` (`brain.TITLE_INTENTS`): Starfish's own `dev.starfish.tv.action.PLAY` plays the library match; Jellyfin's `ACTION_SEARCH` opens its search results. The app sends no other intent. |
| `find_title` | Google TV's global search for the title, then its title page read through accessibility; the best included service by the server's priority list is pressed. Rent and buy are never pressed. Fallback actions (a YouTube search) run when no service has it. |
| `media`, `seek` | the playing app's media session (needs notification access): play, pause, stop, next, previous, seek by or to a time. Netflix ignores a seek while it plays, so the app pauses, seeks, plays and checks the position. |
| `volume`, `mute` | `AudioManager` |
| `key`, `click_text`, `type_text` | accessibility service: back, home, focus moves, select, clicking a label, typing a search |
| `picture`, `power` | Sony IP Control on `127.0.0.1` (`/sony/video`, `/sony/system`) with a pre-shared key set by `tools/tv-assistant.sh psk` |

- X-TV-State sends the installed apps, the foreground app, the volume and, from the media
  session, what is playing and where.
- Errors in an action are caught (`Throwable`), so a failing action never stops the assistant.
- The app's own lines (no speech heard, server offline, an action failed) are pre-rendered in each character's
  cloned voice (`voice/teacher/render_app_lines.py`, `res/raw/NAME_PERSONA.wav`). The app plays them in the voice
  of the character that answered the last turn.
- Test hook: `am start -n dev.tvvoice.assistant/.ConfigActivity --es run '<JSON action list>'`
  runs actions from adb (fixed action types only).

## Edge server (Pi)

One Python process (`ThreadingHTTPServer`) plus llama-server processes, as user systemd units:
`tv-edge` (the server), `tv-brain` (the brain model), `tv-chat` (the chat model).

A turn:

1. Speech check, then speech-to-text. Silero VAD (onnxruntime, `VAD=<model path>`) counts 32 ms speech
   frames; a clip with fewer than 3 is silence: no speech-to-text, no brain, action `none` and the
   character's "say again" line, and the turn stays out of the chat history. Speech-to-text writes words
   for silence ("So", "Nah"), so the check runs on the audio (on 109 clips from real use: silent clips had
   at most 1 speech frame, the shortest real word 4). Then Moonshine base, fine-tuned on real turns
   (0.15-0.5 s). Phrases a model invents on silence are dropped.
2. Persona: the earliest character name in the sentence picks who answers and is removed from
   the text; "talk to NAME" switches. The character called last keeps answering until another
   is called (sticky). After a restart, the default persona answers.
3. Follow-up: "play it", "haan chalao", "play your recommendation" soon after a suggestion
   become "play <the suggested title>". A filler word alone ("so") is not a follow-up.
4. Fast parser (`commands.py`): full-sentence patterns for volume, focus moves, select, home,
   back, open app, play a known title, seek ("10 minute aage", "go to 45 minutes"),
   next and previous episode, stop, skip intro, brightness. A negated command ("not on
   YouTube", "netflix mat kholo") is never taken: it goes to the model. Parsed commands answer
   in 0.2-0.7 s.
5. Brain: a fine-tuned LFM2.5-350M on llama-server picks one action as compact JSON. A d-pad move it picks
   counts only when every word of the sentence is a move word ("go up", "neeche do baar"); otherwise the turn
   goes to chat ("are you up?" pressed up on 18 Dec). Likewise select needs a press or choose word ("ok",
   "click", "ise kholo") and seek a number or a time word, so misheard words ("say my name" heard as
   "se se inhale") never jump or press. A volume or brightness change needs a sound, picture or direction
   word, a number, or a change of the same kind just before ("it's raining here" turned the volume down).
   A search for a phrase with no title in it ("an amazing movie", "any one of them") goes to the chat model,
   which suggests one; a one-word mishear asks again instead of suggesting a title. The fixed
   part of its prompt is cached in a saved slot; a turn reads only the changing tail. When it
   picks `chat`, generation stops at once and the chat model answers. The live brain (lfm350c5b) was
   trained before next, previous, seek, stop and skip intro existed, so its prompt keeps the old playback
   line; brains trained on the full line (lfm350c6 on) run with `BRAIN_LEGACY=0`. The prompt ends with
   the recent turns (recap); training rows carry recaps too: follow-ups ("30 more" after a volume change)
   and unrelated earlier turns to ignore.
6. Chat (`chat.py`): LFM2.5-1.2B-Instruct, one llama-server slot per character
   (`--parallel 4`, 8k tokens each). Each conversation is append-only: the server reads only
   the new turn, and a fresh conversation restores the character's saved system prompt. It
   keeps up to 100 exchanges and forgets after 30 minutes of quiet. Command turns are written
   into it, title included, so the chat knows what the TV did. Titles suggested and played are
   added to questions that may ask about them. The system prompt carries a short fact sheet of the
   character's life (`lore` in `personas.toml`) for questions such as "who is your wife?". The rules forbid assistant talk ("I'm here to help"),
   calling the user by the character's own name, a lead-in without the answer, and suggesting a title the
   user turned down. Suggestions are English-language titles unless the user asks for Hindi, Bollywood or
   an Indian actor (Hindi titles sound wrong in the English voices); a suggested Indian title the user did
   not ask for is swapped for one of the config's `picks` (list: `INDIAN_TITLES`, default
   `indian-titles.json`). A question that names someone from the characters' lives (`lore_people` in `personas.toml`) goes to
   chat, not web search. A sentence ends at "!", "?" or a single period, never at an ellipsis.
7. Actions: `brain.plan_actions` turns the decision into app actions. A search with no app
   named becomes `find_title` (priority `prefer_apps`, default Netflix, Prime Video,
   JioHotstar); clips, songs, trailers and news go to a YouTube search; a named app opens the
   title's page from the title lookup (`where.py`), or, for an app with a title intent, hands it the
   title (Starfish plays it, Jellyfin shows its search). A query that is a request, not a title
   ("play a movie", or a misheard command), is never searched: Google TV's search belongs to
   Google's assistant, which answers a sentence aloud. The persona asks again instead. `web_search` queries SearXNG and a second
   model call writes the answer.
8. Safety: power off from a model needs an explicit TV-off phrase; replies that claim an action
   that did not happen, or that use Hindi words, are dropped.
9. Speech: a fixed reply that exists in the pre-rendered cache plays as recorded in the
   character's voice; any other text goes to that character's Piper voice, sentence by
   sentence, while the model still writes the rest.

Every turn is saved (audio + JSON) under `TURN_LOG`. Each record has the timings
(upload, speech-to-text, brain, text-to-speech, first audio, total), what was heard, the
decision, the actions, and `models`: the speech-to-text model, `parser` or the brain model
file, the chat model, the web-answer model, and the voice file with a sha1 prefix (or
`cached-line`). Model names are read from each llama-server and refreshed every minute.

`TEST_HOOKS=1` adds typed input (`X-Text`) and `POST /test/reset` for the benchmark. It is
never set on the live server.

## One-model brain (built, not live)

`server/onebrain.py`, enabled with `ONEBRAIN_URL`: one fine-tuned model writes the action line
(`chat`, or compact JSON) and the in-character reply in one pass, with one append-only
conversation per character. Students are distilled from a large teacher on whole evenings and
measured with `tools/tvbench.py`. None passes the deploy gate yet. Design, data and results:
`docs/specs/one-model-brain.md`.

## Tools (action groups)

A model may only choose actions from the groups in its prompt. A group is a set of actions plus
one prompt line (`brain.TOOLS`): TV (apps, search, volume, nav, playback, web, tv_picture) and
home (lights, ac, fan, timer, media, computer). Config `tools` selects the groups. The brain is
trained on random tool lists, including rows where the needed group is missing and the right
answer is "I can't do that yet". Actions with no executor yet are answered in chat
(`NOT_READY` in `edge_server.py`).

Voice may only trigger fixed actions. No action builds a shell command or an agent prompt from
transcribed text. Actions on other machines are fixed scripts.

## Training (PC)

| Part | Tool | Notes |
|---|---|---|
| Speech-to-text | `voice/speech/loop_stt.py` (nightly) | Whisper large-v3-turbo labels real turns; fine-tune; deploy only if the held-out real and Hinglish sets do not get worse |
| Brain | `voice/teacher/distill_brain.py`, `train_brain.py` | teacher-labelled commands; scored on `data/brain/gold.tsv` |
| Brain gap rows | `voice/teacher/make_gap_rows.py`, `build_brain_set.py` | teacher-written rows for the kinds of turns missed in real use (next episode, seek, "by 10", follow-ups, complaints, can't-do, fillers, app + title), with misheard variants; kept only when the teacher, labelling again without the hint, agrees, and the rule parser does not read a chat row as a command |
| Chat model | `voice/teacher/chat_data.py`, `train_onebrain.py --chat-model` | teacher evenings replayed exactly as `chat.py` sees them (system prompt, command turns as notes, "(Facts: ...)" hints); LoRA, loss on chat replies only; scored by the memory and real suites and `tools/tvjudge.py` |
| One-model students | `voice/teacher/make_evenings.py`, `train_onebrain.py` | teacher-written evenings checked against gold; LoRA, loss on replies only |
| Character voices | `voice/teacher/` (Chatterbox teacher), `voice/piper/` (Piper students) | chosen by Whisper WER and speaker similarity (`voice/piper/judge_voice.py`) |
| Benchmark | `tools/tvbench.py`, `tools/tvjudge.py` | runs through a test edge server: on the Pi (final gate) or on the PC (`tools/bench_pc.sh`: same model files, llama.cpp on the GPU, speech-to-text, speech check and voices on the CPU at the Pi's package versions). Suites: memory, real, typed actions, audio (older real clips), live (clips from real use with the screen that was showing and earlier turns replayed; gold `none` for silence), rude. Every run appends its models, code version and scores to `data/bench/runs.jsonl`; the edge reports its models at `GET /models` |

The GPU runs one job at a time: training, or one batch-generation server, never both.

## Measured on the Pi

| Part | Time |
|---|---|
| Speech-to-text (Moonshine base fine-tune) | 0.15-0.5 s |
| Parsed command, end of upload to first audio | 0.2-0.7 s |
| Brain decision (350M, cached prefix) | about 1.2-1.4 s |
| Chat first sentence (1.2B) | about 1.5-2.5 s |
| Piper sentence | 0.1-0.4 s |
| Prompt read / generation, 1.2B Q4_0 | about 140 / 15 tokens per second |
| Prompt read / generation, 350M Q4_0 | about 470 / 52 tokens per second |

## Choices and rejected options

| Option | Result |
|---|---|
| Catch the mic key with an accessibility service | Not possible. The key never reaches the Android input system. |
| Read the remote's direct audio pipe (`AUDIO_STREAM_KEY`) | Only sent when the assistant is Google's own package. |
| Hotword APIs (`AlwaysOnHotwordDetector`) | Need system permissions; a sideloaded app cannot use them. |
| TV built-in far-field mic | About 40 dB quieter than the remote. Hands-free on it hung the audio driver. |
| Keyword spotting (sherpa-onnx KWS) for wake words | Worked on clean speech, missed real speech at the TV mic level. |
| Whisper base.en on the Pi (faster-whisper) | 2.2 s per command: it always encodes a 30 s window. |
| whisper.cpp small on the Pi, with a vocabulary prompt | Accurate (19% WER) but 2.5-4.7 s per command. |
| Moonshine tiny | 0.2 s, but too many recognition errors. |
| LFM3-Omni-2B as speech-to-text | 32% WER on real turns and 89% on Hinglish, against 15% for the fine-tuned Moonshine. |
| Whisper forced to English without a prompt | Maps Hindi words to English sound-alikes. The vocabulary prompt fixes most. |
| Whisper in Hindi mode | Writes Devanagari and loops on English sentences. |
| A GPU server serving turns from the PC | Dropped: everything that serves a turn runs on the Pi. |
| vLLM for serving | Not used on the Pi. Used on the PC only to generate training data (NVFP4 teacher, about 4x llama.cpp); it crashed under load twice, so runs restart by seed. |
| Untuned Qwen3.5-0.8B as the brain | 55% on the test set; too weak without fine-tuning. |
| The 350M brain writing chat replies | Could not hold a conversation (0 of 3 recall questions). |
| Example exchanges as fake chat turns | The model took them for things the user had said. They live in the system prompt. |
| Shared chat history across personas | Small models copied one persona's lines into another's replies. |
| Android's screen brightness setting | Does not drive the Sony backlight. Sony IP Control does. |
| Q4_K_M for students on the Pi | Prompt reading half as fast as Q4_0, no clear accuracy gain. |
| llama.cpp built with KleidiAI on the Pi | Slower than the default build for Q4_0. |
| Speculative decoding on the Pi | Not tried: memory-bandwidth bound, short replies, and the small and large students do not share a tokenizer. |
| WebSocket / WebRTC | Chunked HTTP needs no extra library in a Gradle-free app. |
