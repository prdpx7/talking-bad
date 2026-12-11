# Brain distillation

## Goal

A small brain LLM (0.8B to 2B parameters) that picks the right action as often as the 4B
teacher or better, runs on a Pi 5 CPU or a phone in about a second, and learns new home tools
from the prompt without retraining.

## Format

Input: a system prompt (persona, enabled tool groups, installed apps, screen, volume, recap)
and the user's sentence. Output: JSON `{action, app, level, query, say}`. Fine-tuned models get
no few-shot examples, which keeps the prompt short.

## Data

`voice/teacher/distill_brain.py` builds rows:

- Templates with known answers ("gold"): apps, titles, numbers, Hindi and English verbs, home
  devices, the computer group. The teacher (Qwen3.5-4B) only writes `say`; when its action
  disagrees with the template, the template wins.
- Paraphrases the teacher writes for a topic, labelled by the teacher.
- Whisper mishears are applied to a quarter of the template sentences ("kam" to "come",
  "khol" to "cool", persona names to sound-alikes).
- Hindi numbers 1-100 and digits, in ranges that fit the action (volume, AC, fan, timer).
- Random tool lists per row. In about 12% of rows the needed group is removed and the answer
  becomes chat: "I can't do that yet".
- The prompt is built before the teacher decides. Built after, its recap contains the answer
  and the student learns to copy it.

`build_brain_set.py` merges files, rebuilds every prompt with the current wording, drops
sentences that are in the test set, and repeats rare actions' gold rows up to 80.

## Training

`train_brain.py` (Unsloth): LoRA rank 32 on all linear layers, learning rate 1e-4, 2 epochs,
loss on the reply only (Unsloth `train_on_responses_only` with the model's chat markers), then
merge and export GGUF (bf16; quantize for the device afterwards).

## Test

`data/brain/gold.tsv`: hand-labelled sentences with the persona, action, app, level, query and
the tool groups to show. `eval_brain.py` scores a model served by llama-server. A row passes on
the action plus the app, level and query where they matter. The user's own recorded sentences
are part of it and must all pass.

## Results so far

Test set: 198 hand-labelled rows (`data/brain/gold.tsv`), LLM alone (no rule shortcuts, no
few-shot turns), with the code slot checks. Household voice: 24 recorded commands through the
current, untrained Whisper (its transcripts limit every model).

| Model | Training | Size | Test set | Household voice | GPU s/turn |
|---|---|---|---|---|---|
| Qwen3.5-4B (teacher) | none | 4.2 GB | 86.9% | - | 0.77 |
| Qwen3.5-2B | LoRA, v2 data | bf16 | 92.9% | 75% | 0.28 |
| LFM2.5-1.2B | LoRA, v2 data | 731 MB (Q4) | 91.4% | 25% | 0.18 |
| Qwen3.5-0.8B | LoRA, v2 data | 542 MB (Q4) | 90.9% | 25% | 0.27 |
| **LFM2.5-350M** | **full, v2 data** | **229 MB (Q4)** | **92.4%** (93.9% bf16) | 29% | 0.13 |
| SmolLM2-360M | full | 386 MB (Q8) | 78.3% | 17% | - |
| SmolLM2-135M | full | 145 MB (Q8) | 48.0% | 13% | - |

On the Pi 5 CPU (4 threads, one request at a time): LFM2.5-350M Q4 3.6 s per turn, Qwen 0.8B Q4
3.6 s (p90 9.7 s), LFM2.5-1.2B Q4 10.7 s. 2.2 s of the 350M's time is reading the 512-token prompt
again on every turn; about 1.4 s is the 45-token answer.

Compact format (in training): the fixed part of the prompt first and the changing part last, so
llama-server reuses the cached prefix; the answer holds only the keys that matter, with `say`
only for chat and web search (`Brain.compact`, `build_brain_set.py --compact`). Expected on the
Pi: 0.5-0.8 s per turn.

## Open

- Score and time the compact LFM2.5-350M on the Pi.
- Clean `say` in action rows that echo the user (dropped anyway in the compact format).
- Larger and harder test set: automatic variants of each gold row (mishears, fillers, number forms).
