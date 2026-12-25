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
- The app's name, icon and banner are in `res` (made by `tools/make_logo.py`). A local build can replace
  them with files in `data/branding/<app>/res` (not tracked), which `android/build.sh` copies over `res`. Google TV's round app tiles need an adaptive icon (background and
  foreground layers); without one the launcher draws a text tile from the app name. The launcher keeps a
  tile's name and icon until `versionCode` changes, so raise it when they change (20 Dec: the tile showed
  the old name through reinstalls and a TV restart at versionCode 0).
- The app runs the actions itself (`Actions.java`), with no adb:

| Action | How |
|---|---|
| `open_app`, `open_url` | launcher intents; a title link, then "Who's watching?" passed by pressing the focused profile |
| `play_title` | an app's title intent with the title as `SearchManager.QUERY` (`brain.TITLE_INTENTS`): Starfish's own `dev.starfish.tv.action.PLAY` plays the library match; Jellyfin's `ACTION_SEARCH` opens its search results. The app sends no other intent. |
| `find_title` | Google TV's global search for the title (the `search` text: the title plus "movie" or "show" from the catalogue's type, because a bare title that reads like chat, such as "Dude", makes Google's assistant answer aloud; "Dude movie" goes to results silently), then its title page read through accessibility; the best included service by the server's priority list is pressed. Rent and buy are never pressed. Fallback actions (a YouTube search) run when no service has it. The pill shows each step ("Finding X…", "Opening in Netflix…"), and it is paced like a person with a remote: the title page is held (`SEEN_MS` 900), the focus walks down the services list a row at a time (`STEP_MS` 400) and rests on the choice (`CHOSEN_MS` 900) before it is pressed. A fallback title link shows its own "Opening in X…" step, not the YouTube one. When nothing can be pressed, the log lists the page's buttons. |
| `media`, `seek` | the playing app's media session (needs notification access): play, pause, stop, next, previous, seek by or to a time. Netflix ignores a seek while it plays, so the app pauses, seeks, plays and checks the position. |
| `volume`, `mute` | `AudioManager` |
| `key`, `click_text`, `type_text` | accessibility service: back, home, focus moves, select, clicking a label, typing a search |
| `picture`, `power` | Sony IP Control on `127.0.0.1` (`/sony/video`, `/sony/system`) with a pre-shared key set by `tools/tv-assistant.sh psk` |

- X-TV-State sends the installed apps, the foreground app, the volume and, from the media
  session, what is playing and where.
- Errors in an action are caught (`Throwable`), so a failing action never stops the assistant.
- The app's own lines (no speech heard, server offline, an action failed) are pre-rendered in each character's
  cloned voice (`train/voice/render_app_lines.py`, `res/raw/NAME_PERSONA.wav`). The app plays them in the voice
  of the character that answered the last turn.
- Test hook: `am start -n dev.tvvoice.assistant/.ConfigActivity --es run '<JSON action list>'`
  runs actions from adb (fixed action types only).

## Edge server (Pi)

One Python process (`ThreadingHTTPServer`) plus llama-server processes, as user systemd units:
`talking-bad-edge` (the server), `talking-bad-router` (the brain model), `talking-bad-brain` (the chat model).
Its Python packages are in `server/requirements-edge.txt` (numpy, onnxruntime, tokenizers, piper-tts).
Install steps: `docs/setup.md`; training each model: `docs/training.md`; the dashboard: `docs/telemetry.md`.

The stack runs in one of two modes, chosen by a mode file that `talking-bad-brain`, `talking-bad-edge` and the dashboard
read (a symlink, switched with `stack_mode.sh one|2model` on the Pi; units, script and mode files are in
`server/deploy/`):

- one-model: the one-model brain alone on `talking-bad-brain` (four persona slots), `talking-bad-router` stopped,
  `ONEBRAIN_URL` set, `STATEFUL_RULES=0`. A web search is answered with the top result's first clean
  sentence (`WEB_ANSWER=snippet`): the fine-tuned models cannot summarise results (asked to, they
  echo snippets or leak their action format). Searches name their engines (`SEARCH_ENGINES`, default
  Brave, Yahoo, DuckDuckGo): SearXNG's default set returned nothing on 20 Dec.
- two-model: the 350M brain on `talking-bad-router` and the chat model on `talking-bad-brain` (`CHAT_URL`). Kept as the
  one-command rollback, with its own copy of the server code.

A turn:

1. Speech check, then speech-to-text. Silero VAD (onnxruntime, `VAD=<model path>`) counts 32 ms speech
   frames; a clip with fewer than 3 is silence: no speech-to-text, no brain, action `none` and the
   character's "say again" line, and the turn stays out of the chat history. Speech-to-text writes words
   for silence ("So", "Nah"), so the check runs on the audio (on 109 clips from real use: silent clips had
   at most 1 speech frame, the shortest real word 4). Then Moonshine base, fine-tuned on real turns
   (0.15-0.5 s). Phrases a model invents on silence are dropped.
   Early speech-to-text (`EARLY_STT=0.3`, live since 21 Dec): the speech check runs on the upload as it
   arrives (same 512-sample frames, so the same count). Once speech is followed by 0.3 s of quiet,
   speech-to-text starts in the background on the audio so far plus 0.8 s of silence (`EARLY_STT_PAD`),
   while the TV still waits for its own 700 ms of quiet. If more speech arrives, that result is dropped and
   speech-to-text runs on the whole clip, so a pause mid-sentence never cuts the user off. Without the
   padding the live model misread more (100 real turns: 30.1% -> 32.9% word errors); with it 30.6%. Pi,
   same 100 turns uploaded in real time: end of upload to words p50 0.33 -> 0.01 s, p90 0.54 -> 0.27 s.
2. Persona: the earliest character name in the sentence picks who answers; "talk to NAME" switches.
   The character called last keeps answering until another is called (sticky). After a restart, the
   default persona answers. The name is taken off the text only where it addresses the character
   (`brain.strip_vocative`): at the start, after an optional greeting ("hey NAME, open Netflix"), or at
   the end. A name inside the sentence stays, so a question about the character keeps its subject.
   "talk to NAME ..." passes the whole sentence on.
3. Follow-up (`follow_up_rule`): soon after a suggestion, a line that asks to play it becomes
   "play <the suggested title>" before the brain sees it. Three patterns, tried in order:
   `PLAY_IT` (the whole line is "play it", "haan chalao", "yes", "play your recommendation", with
   fillers), `PLAY_IT_TAIL` (up to 4 words of lead-in before "play it": "I'm saying alright then, play
   it", or the same lead-in misheard), `PLAY_RECOMMENDED` (a play word and a garbled "recommended" or
   "suggested": "the movie which you recommended" heard as "The Movie Vichyra Commanded"). The last two
   need 10 words or fewer and no negation word (`NOT_PLAY`: "no, don't play it"). The rule runs only
   within `PICK_TTL_S` (600 s) of a suggestion: a chat reply with "say play <title>", "how about
   <title>" or "try <title>". A filler word alone ("so") is not a follow-up.
4. Fast parser (`commands.py`): full-sentence patterns for volume, focus moves, select, home,
   back, open app, play a known title, seek ("10 minute aage", "seek 10 minutes forward", "go to 45 minutes"),
   next and previous episode, stop, skip intro, brightness, and short Hinglish commands the
   one-model brain missed ("ise kholo" select, "pichle episode pe jao" previous, "awaaz wapas la"
   unmute, "bahut tez hai" volume down, a bare "forward" a 10 s seek). Each must be the whole
   sentence: "bahut tez baarish ho rahi hai" is not a volume command. A parsed action with no
   prepared line of its own (seek, previous) says the character's short "done" line. A negated
   command ("not on YouTube", "netflix mat kholo") is never taken: it goes to the model. A play whose title refers
   back to something said earlier ("the one you suggested", "the second one", "wahi wala":
   `REFERS_BACK`) also goes to the model, which has the conversation. Parsed commands answer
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
   Recommendations (`commands.pick_ask`, `commands.moods`): a plain "recommend something" gets the
   character's recorded question about the mood (`ask_mood` lines: "Action, comedy, something scary?").
   The answer within 60 s ("something funny", "scary", "surprise me") picks a random title of that genre
   from `RECOMMEND` in `edge_server.py` (about 130 well-known films, each with genres and one line about
   it; config `recommend` adds more), carried by a service the user pays for and not suggested in the
   last 30, said after one of the character's `pick` lead-ins. "Something else" within 3 minutes stays in
   the same genres. An ask with a genre ("suggest a comedy") picks at once; one with a language or "like
   X" goes to the model. The flow is on for a character only when its `ask_mood` lines exist. When the
   model does suggest a title for a plain ask, it is swapped for a random one the same way. The pool is
   looked up in the background at start, so picking never waits on the network.
   Jokes (`commands.joke`): "tell me a joke", "make me laugh", "joke sunao" get the character's next
   recorded joke (`jokes` lines) from a shuffled deck, with no repeat until the deck runs out; "another
   one" within 90 s gets the next. A joke about a topic is left to the model.
7. Actions: `brain.plan_actions` turns the decision into app actions. A search with no app
   named first asks the title lookup (`where.offer`): a service the user pays for
   (`subscriptions` in `personas.toml`, default `prefer_apps`) or free YouTube has it: then `find_title`
   opens it the way a person would, through Google TV's search and title page, picking the first
   service in `prefer_apps` order (Netflix, Prime Video, JioHotstar), whichever app is on screen. The
   lookup's title link is only the fallback when that page fails: Netflix shows its home page for a
   title link, so a link never goes first; a title only on another installed service gets a question in the character's words
   (`need_sub` lines: "it's on Sony LIV, but you don't have that subscription. Open it anyway?"),
   and a plain yes or no in the next 60 s (`commands.answer`) opens it or leaves it (`sub_declined`),
   without the model; a service not on the TV is named (`not_here`). The model's history records
   that it asked. Suggested titles are looked up in the background so "play it" finds them cached.
   A title the lookup does not know becomes `find_title` (priority `prefer_apps`, default Netflix,
   Prime Video, JioHotstar); clips, songs, trailers and news go to a YouTube search; a named app opens the
   title through `find_title` with that app alone (the lookup's link as fallback), or, for an app with a title intent, hands it the
   title (Starfish plays it, Jellyfin shows its search). A query that is a request, not a title
   ("play a movie", or a misheard command), is never searched: Google TV's search belongs to
   Google's assistant, which answers a sentence aloud. The persona asks again instead. `web_search` queries SearXNG and a second
   model call writes the answer.
   A one-word "play X" the parser would search, within 10 minutes of a suggestion, that is neither a known
   title nor exactly a catalogue title, is most likely "play it" misheard ("play it dude" heard as "Play
   Dud", which searched the film "Dude"): within a minute it plays the suggestion, later the model
   decides. One-word catalogue titles need an exact match (`where.exact`). Spoken text says titles as
   people do (`spoken_titles`: "The Godfather Part II" is said "The Godfather 2", not "Part Roman 2").
8. Safety: power off from a model needs an explicit TV-off phrase; replies that claim an action
   that did not happen, or that use Hindi words, are dropped.
9. Speech: a fixed reply that exists in the pre-rendered cache plays as recorded in the
   character's voice; any other text goes to that character's Piper voice, sentence by
   sentence, while the model still writes the rest. A bare greeting ("hey", "what's going on",
   "kaise ho": `commands.greeting`) skips the model: the character answers with one of its
   recorded `hello` or `how_are_you` lines (`personas.toml`), never the same twice in a row,
   and the model's history records it. Piper rushed and garbled short model replies such as
   "What do you need?" (5.8 words/s on 20 Dec; the recorded voice runs at about 2.1). The
   lines are rendered on the GPU (`train/voice/render_lines.py --verify`) and approved by
   ear before they go live.

Every turn is saved (audio + JSON) under `TURN_LOG`. Each record has the timings
(upload, speech-to-text, brain, text-to-speech, first audio, total), what was heard, the
decision, the actions, and `models`: the speech-to-text model, `parser` or the brain model
file, the chat model, the web-answer model, and the voice file with a sha1 prefix (or
`cached-line`). Model names are read from each llama-server and refreshed every minute.
Since 20 Dec each record also has `context`, what the brain knew before the turn: the last
suggestion and its age in seconds (`last_pick`, `pick_age_s`), the follow-up rule that fired
(`follow_up`), the text the brain got when it differs from what was heard (`brain_in`: name taken
off, or follow-up rewrite) and the recap of the last 3 turns in its prompt (`recap`). With the
one-model brain the decision also keeps the model's raw action line (`raw`, first 160 characters),
so an audit can tell a model error from a server mapping error.

Telemetry page (`server/telemetry.py` + `telemetry.html`, port `TELEMETRY_PORT`, default 8770): live
system and service metrics, and recent turns grouped into sessions (a 20-minute gap starts a new one).
Each turn shows its context. Turns and sessions have share links (`#t=REF`, `#s=START`); the reference
is the recording name or the time. `GET /api/turn?ref=REF` finds a turn in the whole log, so a link
still opens after the turn leaves the recent list. "Copy for chat" copies a plain-text summary of a
turn: heard, reply, decision, TV actions, context, the up to 3 turns before it in the same sitting,
timings, models, recording and link. On plain HTTP the page falls back to the old copy command.
A service is up when its health endpoint answers and, if systemd has its unit loaded, the unit has a
main process. Without units (`scripts/serve.sh`) the health endpoint alone decides; before this the page
always said "0 of N services up" there. `tools/demo_turns.py` writes the made-up turns used for the
screenshots in `docs/images/`.

`TEST_HOOKS=1` adds typed input (`X-Text`) and `POST /test/reset` for the benchmark. It is
never set on the live server. `STATEFUL_RULES` (default 1) switches the server's stateful
corrections: the follow-up rule, the redirect of questions about people in the characters' lives
from web search to chat, and the title swaps (an Indian title the user did not ask for, a suggested
title no installed app has). Test stacks run with `STATEFUL_RULES=0`, so a model is judged on its own.

## One-model brain

`server/onebrain.py`, enabled with `ONEBRAIN_URL`: one fine-tuned model writes the action line
(`chat`, or compact JSON) and the in-character reply in one pass, with one append-only
conversation per character. Students are distilled from a large teacher on whole evenings and
measured with `bench/tvbench.py`. Design, data and results: `docs/specs/one-model-brain.md`.
one12g runs live in the one-model mode (20 Dec): with the parser above it scores typed 98.1%, voice
95.7%, false power off 0, and beats the two-model stack on memory (123 vs 118 of 128) and chat first
audio (1.77 vs 2.53 s p50). It is behind on garbled live clips (89.9% vs 94.9%), a speech-to-text
gap: on human transcripts it scores 96.0% vs 93.9%.

The fast parser runs first on this path too. The model's action then goes through the same guards as
the brain path: power off needs an explicit TV-off phrase, and `brain.not_meant()` (shared by both
paths) turns a key press, select, volume or brightness change or seek that the words do not support
into a chat turn. A blocked turn says a safe line; the model's reply is still read to its end in the
background, so the conversation history stays exact.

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
| Speech-to-text | `train/stt/loop_stt.py` (nightly) | Whisper large-v3-turbo labels real turns; the user's own transcripts in `data/speech/human-labels.jsonl` replace Whisper's; clips in any of the three test sets (real, hinglish, live) never enter training; fine-tune; deploy only if the held-out real and Hinglish sets do not get worse. The persona score picks each clip's persona from a fresh state (no sticky persona from the clip before) |
| Speech-to-text v2 (candidate, not live) | `train/stt/train_moonshine_v2.py` | full fine-tune of Moonshine Streaming small (123M) with the recipe of the live model: no English replay, batch 32, warmup then cosine decay, household recordings repeated 3x, a checkpoint per epoch picked by the speech gate (word error rate), not by dev loss. Export with `python -m moonshine_voice.lora --export --graphs all`, then the moonshine repo's `scripts/quantize-streaming-model.sh` (int8, per-channel). On held-out real turns and live clips it beats the live model, int8 included; short words, silence padding and some titles still lose commands, so it is not deployed |
| Brain | `train/brain/distill_brain.py`, `train_brain.py` | teacher-labelled commands; scored on `data/brain/gold.tsv` |
| Brain gap rows | `train/brain/make_gap_rows.py`, `build_brain_set.py` | teacher-written rows for the kinds of turns missed in real use (next episode, seek, "by 10", follow-ups, complaints, can't-do, fillers, app + title), with misheard variants; kept only when the teacher, labelling again without the hint, agrees, and the rule parser does not read a chat row as a command. Round 3 (20 Dec) targets one12e misses and shortcuts: select on any screen ("ise kholo", never open_app), too loud without the word volume, leave what is on screen (back, never power off), Hinglish fact questions (web search, never a d-pad move), search in a named app for short names, "put something good on", mood requests (chat suggests one title) and cold ambiguous lines with nothing before them (play, next or ask again; never a title) |
| Chat model | `train/brain/chat_data.py`, `train_onebrain.py --chat-model` | teacher evenings replayed exactly as `chat.py` sees them (system prompt, command turns as notes, "(Facts: ...)" hints); LoRA, loss on chat replies only; scored by the memory and real suites and `bench/tvjudge.py` |
| One-model students | `train/brain/make_evenings.py`, `train_onebrain.py` | teacher-written evenings checked against gold; LoRA, loss on replies only. `--focus` makes follow-ups messy ("I'm saying alright then, play it") and adds picks from three suggestions ("play the second one"). `--focus2 VERIFIED MOOD COLD` inserts verified gap rows as command turns, mood requests, cold openers and "what was my last question?" turns |
| Speech noise in evenings | `train/brain/noisy_turns.py` | about 28% of user lines (`--frac`) are spoken by multilingual Chatterbox in English mode, cloned from real household clips of 3-8 s (test-set clips excluded), given room noise (10-25 dB SNR) and a TV-mic band (100 Hz-6 kHz), and transcribed by the live Moonshine model. `train_onebrain.py` gives the model this `heard` text; the gold action and reply stay. Lines a later recall question quotes (facts, the first lines, the turn before "what was my last question?") stay clean, and so do empty transcripts and Chatterbox babble (more than 3 words longer than the line). `--shard k/n` runs several on one GPU; `--merge` joins them |
| Character voices | `train/voice/` (Chatterbox teacher and Piper students) | chosen by Whisper WER and speaker similarity (`train/voice/judge_voice.py`) |
| Benchmark | `bench/tvbench.py`, `bench/tvjudge.py` | runs through a test edge server: on the Pi (final gate) or on the PC (`bench/bench_pc.sh`: same model files, llama.cpp on the GPU, speech-to-text, speech check and voices on the CPU at the Pi's package versions). Suites: memory, real, typed actions, audio (older real clips), live (clips from real use with the screen that was showing and earlier turns replayed; gold `none` for silence), rude. A gold label may list other accepted actions (`alt`), honoured by the audio and live suites. Every run appends its models, code version and scores to `data/bench/runs.jsonl`; the edge reports its models at `GET /models`. `--texts FILE` ({clip: transcript}) sends another speech-to-text model's transcripts as typed text in the audio and live suites, to score a model that is not on the edge server |
| Session replay | `bench/replay.py` | replays real sessions from their recordings, in order, through a test edge server (`POST /v2/voice` with `X-Stream: 1`, `/test/reset` before each session; a 10-minute gap starts a session), so the conversation state builds up as it did that evening. Compares the actions with the live log and writes `data/bench/replay-NAME.md` and `.json`. X-TV-State is rebuilt from the logged foreground app only. It refuses the live server's port (8765). Nothing reaches the TV. `--pace` uploads in real time (20 ms chunks), as the TV does |
| Early speech-to-text A/B | `bench/early_stt_ab.py` | uploads each clip twice in real time to a test edge server, early speech-to-text off and on (`X-Early-STT`, `X-Early-Pad`), and the server answers right after speech-to-text (`X-STT-Only`, test servers only), so the brain and voices are not timed |

The GPU runs one job at a time: training, or one batch-generation server, never both.

## Distribution

| Piece | Where | Notes |
|---|---|---|
| Brain | Hugging Face `prdpx7/talking-bad`, `brain/` | Q4_0 and Q8_0 GGUF, tag per release (`v1` = one12g). `general.name` is set to the release name, not the run name. LFM Open License v1.0 with the base model's `LICENSE` |
| Speech-to-text | Hugging Face `prdpx7/talking-bad`, `stt/` | stock Moonshine base, exported by `train/stt/export_moonshine.py`. The live fine-tune is not published: it was trained on household voices. Stock 35.7% WER on the 99 live clips, live fine-tune 22.2% (ONNX, PC CPU) |
| Speech check, voices | Silero VAD v6.2.1 (GitHub), `rhasspy/piper-voices` | `tts/` in the Hugging Face repo has only the steps to train voices. The trained character voices are not published: they are cloned from real actors |
| Download and run | `scripts/download.sh`, `scripts/serve.sh` | `hf download` with a pinned `--revision`; `serve.sh` runs llama-server, the edge server and telemetry from the checkout, the same settings as the Pi's one-model mode. It stops llama-server with INT and the Python servers with TERM (background jobs of `sh` ignore INT) |
| llama.cpp build | `scripts/serve.sh`, `docs/setup.md` | `-DCMAKE_BUILD_RPATH_USE_ORIGIN=ON`: the binaries find their shared libraries next to themselves, so the stack folder can be moved. Without it the build folder's absolute path is baked in (the Pi's build needed `patchelf --set-rpath '$ORIGIN'` when the stack folder was renamed on 25 Dec) |
| Server packages | `server/requirements-edge.txt` | `tokenizers<1`: 1.0 removed `Tokenizer.decode`, which `server/moonshine_onnx.py` uses |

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
| Moonshine Streaming small through `moonshine_voice.lora` (LoRA or full, 50% English replay, early stop on dev loss) | Stops after about half a pass over the data; Hinglish 50-57% WER against 40% for the live model. The live model's recipe (`train_moonshine_v2.py`) fixed it. |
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
