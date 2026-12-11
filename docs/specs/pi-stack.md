# Full stack on the Pi

## Goal

Speech-to-text, brain, voices and the server (`server/edge_server.py` + `server/brain.py`) all
running on the Raspberry Pi 5 (16 GB, 4x Cortex-A76 with dot-product instructions), with the best
accuracy on household commands that fits these limits. Android and the TV were dropped as targets
(32-bit TV CPU too slow; the Pi is always on).

Limits, in order:
1. Accuracy on household recordings (target 100% on the recorded commands).
2. Time from end of speech to the start of the reply: under about 2-3 s on the Pi CPU, shared
   with the media services.
3. RAM for the voice stack: about 2-3 GB. Disk is not a constraint.

The earlier 500 MB on-device budget (below) is kept as a reference for smaller setups.

## Reference: a 500 MB budget

| Part | Target | Size | How |
|---|---|---|---|
| Speech-to-text | Whisper base or small, fine-tuned on Hinglish commands | 80-250 MB (int8) | `voice/speech/train_whisper.py --model openai/whisper-base` (or small) on the speech corpus |
| Brain | 135M-360M model, fine-tuned | 90-230 MB (Q4/Q8) | `train_brain.py --full` on the brain data; pick the smallest that scores at least 90% |
| Voices | One multi-speaker Piper (VITS) model, one speaker per character | 60-80 MB | Train on the character voice datasets; Chatterbox is the teacher for extra lines |
| Server logic | Rules, slot checks, tools, persona lines | under 5 MB | Python today; port to the app or a small binary later |
| Runtimes | llama.cpp, sherpa-onnx or whisper.cpp, Piper | 20-40 MB | Native libraries |

Example fits: Whisper base int8 (about 80 MB) + SmolLM2-135M Q8 (about 145 MB) + Piper
multi-speaker (about 75 MB) + runtimes (about 40 MB) = about 340 MB. Whisper small int8 instead
(about 250 MB) gives about 510 MB, so it fits only with a 4-bit brain.

## Why this can work

The domain is small: about 40 actions, a few hundred phrasings, numbers and names. Small models
are enough when:
- the brain only picks the action and slots; replies for actions are fixed persona lines, and
  only chat needs generated text;
- slot checks in code fix numbers, app names and rooms;
- speech-to-text is trained on the household's vocabulary and voices instead of all of speech.

## Measure

- Brain: `voice/teacher/bench_brain.py --quants bf16,Q8_0,Q4_K_M --cpu 4` (gold accuracy, household
  voice accuracy, GPU and CPU time per turn, size).
- Speech: `voice/speech/bench_stt.py` (word error rate and exact matches on household recordings).
- End to end: household recordings through the full small stack.

## Pi runtime

- llama.cpp (`llama-server`) and whisper.cpp (`whisper-server`), built natively on the Pi.
- Piper for the voices (one model per character, or one multi-speaker model).
- `server/edge_server.py`: same HTTP API as the other servers, using `server/brain.py`.

## Measured on the Pi (2026-12-12)

| Part | Setting | Time per command | RAM |
|---|---|---|---|
| Old Pi server (Moonshine + rules + Piper) | as deployed | 0.4-0.8 s total | 433 MB; 2 of 12 household commands right |
| whisper.cpp base | per call, 30 s window | 5.7 s | - |
| whisper.cpp base | audio context sized to the clip, greedy | 2.3 s per call (model loaded each time) | - |
| whisper.cpp base | resident server | 1.14 s | 225 MB |
| whisper.cpp small q5_1 | resident server | 2.63 s | 325 MB |
| Brain LFM2.5-350M Q4 | full prompt every turn | 3.6 s | 523 MB |
| Brain LFM2.5-1.2B Q4 | full prompt every turn | 10.7 s | 1.5 GB |

Conclusions: Whisper is too slow for conversation on this CPU even at base size; Moonshine
(variable-length encoder, 0.36 s on the Pi) fine-tuned on Hinglish is the speech path. The brain
is prompt-bound; the compact format targets 0.5-0.8 s. Target total after both: about 1 s from end
of speech to the reply, with actions executed before the voice (see `app-actions.md`).

## Status

Runtimes built on the Pi (llama.cpp, whisper.cpp natively, Piper in a venv) under the homelab
folder `tv-voice-edge`; brain candidates copied there. `server/edge_server.py` written (JSON
`/v2/voice` without adb). Next: compact brain timing, fine-tuned Moonshine, then the full stack on
the household recording.
