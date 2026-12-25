# Teacher voice model (GPU)

The teacher is the best-quality voice model. It runs only on the GPU, to create character
speech for training the small model that runs on the Pi, and to pre-render fixed replies.

Model: Chatterbox (Resemble AI). Code: `train/`, its own uv project.

## Environment

- Python 3.11 (Chatterbox needs < 3.12), PyTorch 2.15 with CUDA 13.2 (`cu132` index).
  RTX 50xx GPUs need CUDA >= 12.8; 13.2 is the newest build and matches driver 595.
- Chatterbox pins torch 2.6, which has no RTX 50xx support. `pyproject.toml` overrides it.
- `torchaudio` stops at 2.11.1 for CUDA 13.2; it works with torch 2.15.
  `torchaudio.load` needs `torchcodec` (from the same index).
- `setuptools<81`: Chatterbox's watermarker (resemble-perth) imports `pkg_resources`.
  Keep the watermarker on: every output is marked as synthetic.

The dataset pipeline (`train/dataset/`) stays on CUDA 12.8 because faster-whisper's engine,
CTranslate2 4.9, loads `libcublas.so.12` and has no CUDA 13 build.

## Scripts

| Command | What it does |
|---|---|
| `cd train && uv run voice/clone_test.py [CHAR ...]` | Zero-shot cloning with the multilingual model at two emotion settings |
| `cd train && uv run voice/finetune.py setup` | Clone the fine-tuning toolkit at a pinned commit, download the English base model to `models/chatterbox-base/` |
| `cd train && uv run voice/finetune.py train CHAR [--epochs N]` | LoRA fine-tune on `data/datasets/CHAR/` (telephone clips left out) |
| `cd train && uv run voice/pick_reference.py CHAR [--style excited\|calm]` | Try 10 candidate reference clip sets, keep the one whose output scores best |
| `cd train && uv run voice/evaluate.py CHAR [--tuned \| --adapter DIR] [--style S] [--samples N] [--label L]` | Speak the style's test sentences N times each (default 3); score voice similarity and word error rate |

## Styles and references

Chatterbox copies the voice and delivery of a ~10 s reference clip, so the reference matters
more than anything else. Each style has its own reference, test sentences and settings
(`STYLES` in `common.py`):

| Style | Reference clips | Settings |
|---|---|---|
| calm | close to the character's average energy | exaggeration 0.5, cfg 0.5 |
| excited | most energetic, louder than the median | exaggeration 1.2, cfg 0.3 |

Reference clips must be clear (not `phone`), at least 2 s, bright (>= 5 kHz) and clearly the
character (ECAPA >= 0.6). `pick_reference.py` then tests groups of them and saves the best
as `data/teacher-samples/<char>/reference-<style>.txt`. Clips marked `ref` on the review page
override both. Test sentences can be set per character in `characters.toml`
(`excited_sentences`, `calm_sentences`). Profanity is kept: the voice should sound real.

Fine-tuning uses [gokhaneraslan/chatterbox-finetuning](https://github.com/gokhaneraslan/chatterbox-finetuning)
(Apache-2.0), commit `2a6aba3`, unmodified, cloned to `train/voice/third_party/` (not tracked).
It trains LoRA adapters (r=32) on T3, the part that turns text into speech tokens: rhythm,
pacing, pronunciation. S3Gen, the decoder that makes the sound, stays frozen; the voice
timbre comes from the reference clip.

## Scores

`evaluate.py` scores:
- **similarity**: ECAPA cosine between the output and the mean of held-out clear real clips
  of the character. Real clips themselves score about 0.60-0.65; a different character about
  0.12. A listener's choice wins over this score.
- **wer**: word error rate of Whisper large-v3-turbo on the output, after normalizing
  numbers and spelling ("20" = "twenty").

Results so far (Season 4 data only):

| Setup | Similarity, character A | Similarity, character B |
|---|---|---|
| Real held-out clips (ceiling) | 0.658 | 0.668 |
| Multilingual, zero-shot, exaggeration 0.8 / cfg 0.3 | 0.573 | 0.533 |
| Multilingual, zero-shot, exaggeration 0.5 / cfg 0.5 | 0.537 | 0.507 |
| English base, zero-shot, exaggeration 0.8 / cfg 0.3 | 0.539 (wer 0) | not run |

Fine-tuning trial: 106 clips, 10 epochs, 51 s on an RTX 5090 shared with another job;
loss 8.24 -> 5.15; 27.7M trainable of 564M parameters. Expected 5-10 min per character on
full datasets.

Lessons from three seasons:
- 20 epochs did not beat 10, and raised the word error rate.
- Six single samples are too noisy to compare setups; use 3 samples per sentence.
- A LoRA trained mostly on flat lines made the excited style flatter; listeners preferred
  the base model with a good reference.
- Muffled, phone-like clips in the reference make every output sound like a phone call.

## Next

1. Generate training speech for the Pi model and pre-render the fixed replies.
2. Benchmark Pi voice models (Piper fine-tune, Pocket TTS, NeuTTS, Chatterbox Nano).
