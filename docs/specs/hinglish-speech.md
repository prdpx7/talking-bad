# Hinglish speech-to-text

## Goal

Transcribe the household's spoken commands (Hindi, English and mixed) as romanized Hinglish
text, for example "volume kam kar", with no errors on the user's own recorded commands, and
working for other voices in the house.

## Problem

Whisper in English mode maps Hindi words to English sound-alikes ("kam kar" to "come girl").
In Hindi mode it writes Devanagari and loops on English sentences. A vocabulary prompt fixes
many cases but not all. Whisper was not trained on romanized Hinglish output.

## Plan

LoRA on Whisper (large-v3-turbo first; a smaller model later for the Pi or phone) with a
corpus from three sources:

| Source | Content |
|---|---|
| Public code-switched Hindi-English speech | Research datasets (check licenses), transliterated to Latin script with a local transliterator |
| Synthetic | A local Hindi-capable TTS reads the brain training sentences in many voices, with noise and room echo |
| Household | Recorded commands and every press saved by the server (`data/clips/`), corrected by hand, with speed, pitch and noise variants |

Household clips are weighted up. Data stays local; no recordings are published.

## Test

- The user's recorded commands (`data/voice-samples/`): exact text, target 100%.
- A held-out set of household clips, and word error rate on public test data.

## Findings

- Only understanding matters, not spelling: the score is whether the right action happens.
  Replies stay English.
- Untrained methods on the household recording (correct actions, with the fine-tuned 2B brain):
  Whisper translate mode with the vocabulary prompt 20/24, Gemma 4 E2B audio input 19/24, Whisper
  with the prompt (live) 18/24, Whisper translate without the prompt 15/24. The same four commands
  fail in every method.
- On the Pi, Whisper base takes 1.1 s even resident; Moonshine is the speed path.

## Code

- `voice/speech/make_corpus.py`: household clips (20 augmented copies each), FLEURS Hindi with
  romanized text, Chatterbox multilingual commands in 40 reference voices; remote-mic augmentation.
- `voice/speech/parler/parler_voices.py`: Indic Parler-TTS voices (separate environment).
- `voice/speech/train_moonshine.py`, `train_whisper.py`: fine-tunes, household recording held out.
- `voice/speech/bench_stt.py` and `voice/teacher/eval_voice.py`: pluggable speech methods
  (whisper variants, moonshine, llama-server audio models), word error rate and action accuracy.

## Status

Corpus building (household and FLEURS done; synthetic and Parler voices running). Moonshine base
and tiny, then Whisper, train next.

## Moonshine fine-tune results (2026-12-12)

Two training bugs made the first runs worse than the base model; both are fixed in `train_moonshine.py`:
- Labels had no end token (the tokenizer adds none), so the model never learned to stop.
- transformers 5.2 Moonshine shifts labels into decoder inputs and then uses a causal-LM loss that shifts
  them again, so the model learned to skip a token. The trainer now computes the seq2seq loss itself.

Word error rate, held-out speakers (corpus of 4860 clips, first speaker's recording held out):

| model | speaker 1 (24) | speaker 2 (7) |
|---|---|---|
| Moonshine base, not tuned | 63.7% | 63.9% |
| Moonshine base, fine-tuned | 40.0% | 27.8% |
| Moonshine tiny, fine-tuned | 54.1% | 33.3% |
| Whisper large-v3-turbo + prompt | 36.3% | 27.8% |

Export for CPU: `voice/speech/export_moonshine.py` (encoder without the mask, decoder without KV cache).
