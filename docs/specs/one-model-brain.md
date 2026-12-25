# One small model that remembers, acts and stays in character

Status: in progress. Students trained and benchmarked; none passes the deploy gate yet (18 Dec).

## Conditions

- Everything runs on the Raspberry Pi 5 (4 cores, 16 GB, no GPU). Training runs on one RTX 5090.
- Characters first: the persona voices and lines must get better, not worse.
- Voice may only trigger fixed actions. The model picks from a fixed action list; nothing it writes becomes a shell
  command.

## Problem

Today a turn passes through three models: Moonshine for speech-to-text, a 350M fine-tune that picks the action, and
a 1.2B instruct model that writes the chat reply. The two language models do not share a memory, and neither is
trained for this job.

Measured on a real evening, replayed:

- Recall questions ("what did you suggest first?", "which movie did you play?"): 1 to 3 of 7 right with the 1.2B.
- The characters sound generic ("Sure thing!").
- Chat turns take 2 to 4 s to first audio.

## Design

1. **Fast path stays.** `commands.parse` handles clear commands ("volume down", "play it", "Netflix kholo") in
   about 0 ms. Each one is still written into the conversation, so the model knows what happened.
2. **One model for everything else.** A 1.7B to 2B model, fine-tuned on the 5090. For each user turn it writes:
   - one line of JSON with the action (the same decision format the edge server already runs);
   - then the spoken reply, in character.

   For a chat turn the action is `chat`.
3. **One conversation per persona, append-only.** The persona prompt is cached once per persona, in a slot file.
   Each turn adds only the new words (screen state, user text, reply), so a whole evening of memory costs almost
   nothing per turn.
4. **Recall is trained, not bolted on.** The old chat path adds a list of suggested and played titles to recall
   questions. The one model is trained on evenings full of recall questions instead, so it finds names, feelings,
   jokes and titles in the conversation itself. If the benchmark shows gaps, the title list can come back.
5. **Distillation.** A large teacher model on the 5090 writes thousands of whole evenings per persona. The scenario
   script fixes the gold actions and the gold answers to recall questions. Each teacher reply is checked against
   that gold and dropped if it fails. The student trains on the assistant turns only.
6. **Speech.** Moonshine, fine-tuned every night on real turns (see Decisions).

## Decisions so far

- **Speech-to-text stays on Moonshine.** An audio-in model (LFM3-Omni-2B, zero-shot) had 32% WER on the real test
  set and 89% on Hinglish, far worse than the fine-tuned Moonshine.
- **Short action line.** On the Pi a 1.2B to 1.7B model writes 8 to 15 tokens a second, and speech waits for
  the first sentence. So a chat turn starts with the single word `chat`; only real actions are written as JSON.
- **Two students, chosen by the benchmark.** LFM2.5-1.2B-Instruct generates faster (14.5 tok/s on the Pi);
  LFM3-1.7B is newer and stronger (8.3 tok/s). Both are trained on the same data.
- **Teacher:** Qwen3.6-35B-A3B on the 5090. About two thirds of its evenings pass the gold checks.
- **The TV state in each turn** includes what is playing and where ("playing Dune at 0:45:10"), from the app's
  media session, so the model can answer "what am I watching?" and seek from the right place.

## Baseline (live stack, 17 Dec)

| Suite | Result |
|---|---|
| Memory: recall questions in 20 scripted evenings | 35 of 127 (28%) |
| A real evening, replayed | 11 of 15 |
| Actions: labelled commands, typed | 91.6% |
| Audio: real recorded commands, end to end | 92.9% |
| Character (large-model judge, 1 to 5) | 1.77 |
| Chat first audio, p50 | 2.5 to 3.7 s |

## Results (18 Dec, all on the Pi, Q4_0, standard llama.cpp build)

| Model | Memory | Real evening | Typed cmds | Voice cmds | False power off | Character | Chat first audio p50 / p90 |
|---|---|---|---|---|---|---|---|
| Live stack + default-app rule | 28% | 11/15 | 94.8% | 92.9% | 0 | 1.77 | 3.73 / 6.59 s |
| one12a (1.2B, first data) | 90% | 10/15 | 81.2% | 60.0% | 18 | 3.32 | 1.74 / 2.41 s |
| one12c (1.2B, openers, rude lines) | 96% | 14/15 | 88.3% | 90.0% | 0 | 3.44 | 1.67 / 2.25 s |
| one035a (350M) | 88% | 13/15 | 81.8% | 88.6% | 0 | 3.52 | 0.88 / 1.22 s |
| one12d (1.2B, + negations, web questions, power-off boundaries) | 97% | 14/15 | 93.5% | 94.3% | 0 | 3.43 | 1.73 / 2.29 s |
| one035b (350M, same data) | 91% | 14/15 | 81.8% | 90.0% | 0 | 3.53 | 0.86 / 1.19 s |
| one17a (LFM3-1.7B) | 94% | 15/15 | 88.3% | 84.3% | 0 | 3.57 | 2.18 / 2.74 s |

Deploy gate: typed and voice commands at least as good as the live stack, and zero false power off.
Also measured: Q4_K_M reads prompts at half the speed of Q4_0 on the Pi; the KleidiAI build is slower than the
standard build for Q4_0; the CPU governor makes no difference. The teacher runs about 4x faster as NVFP4 on vLLM
than as GGUF on llama.cpp, but vLLM 0.25.1 crashed twice under load (CUDA illegal memory access).

## Benchmark (`bench/tvbench.py`)

Every candidate runs on the Pi through the same harness:

- **Actions:** real recorded commands and Hinglish clips, gold labels from `data/testset/`. Exact action, app and
  query.
- **Memory:** scripted evenings with recall probes; the gold answers come from the script.
- **Character:** the teacher scores each reply against the persona description, from 1 to 5.
- **Latency:** time from the end of upload to first audio, p50 and p90.

A model ships only if it beats the live stack on actions and memory, does not lose on character, and has p50
first audio under 1.5 s.
