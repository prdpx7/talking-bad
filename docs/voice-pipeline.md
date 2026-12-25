# Voice dataset pipeline

Turns episodes of a show into one dataset per character: clean single-speaker clips with
transcripts, in LJSpeech layout (`wavs/*.wav` + `metadata.csv`), 22.05 kHz mono.

Needs an NVIDIA GPU (tested on an RTX 5090, 32 GB), `ffmpeg` and `uv`.

## Steps

All commands run from the repo root. `train/dataset/run.sh` creates the Python environment on
first use and sets the library path for the CUDA 12 libraries that faster-whisper needs.

### 0. Characters

```sh
cp train/dataset/characters.example.toml data/characters.toml
```

For each character, give a few regular expressions for lines only that character says
(a nickname only they use, a catchphrase). These are the anchors. Two correct anchors are
enough; the voice matching finds the rest.

### 1. Extract dialogue and transcripts

```sh
train/dataset/run.sh extract_dialogue.py /path/to/show/*s03e*.mkv
```

Per episode, in `data/work/<sNNeNN>/`:
- `vocals.flac`: dialogue only. BS-RoFormer (`model_bs_roformer_ep_317_sdr_12.9755`)
  removes music and effects.
- `words.json`: Whisper large-v3 transcript with word timestamps.

About 3.5 min per 50-min episode on an RTX 5090. Run one process at a time; separation
uses the whole GPU, and two processes are not faster.

### 2. Label speakers

```sh
train/dataset/run.sh label_speakers.py --dry-run         # expected sizes for several settings
train/dataset/run.sh label_speakers.py --sim 0.5 --margin 0.08
```

1. Utterances: Whisper segments split where words are more than 0.5 s apart.
2. A voice embedding (ECAPA, SpeechBrain) for each utterance.
3. Anchor utterances give each character a starting centroid.
4. Self-training: take utterances similar to the centroid (`--sim`) and closer to it than to
   any other character by `--margin`; rebuild the centroid from the best 300; repeat.
5. Filters: 1.5-12 s long, mean word probability >= 0.6, and every 1.5 s window still
   matches the character (drops clips with a second voice).

Output: `data/datasets/<character>/` and 20 random clips in `data/review/<character>/`.
**Listen to the review clips before training.** If a wrong voice shows up, raise `--sim`
or `--margin`, or fix the anchors.

Catchphrases: lines matching a character's `phrases` patterns in `characters.toml` get a
looser check (0.4 s minimum, lower similarity, no word-probability filter) and go to
`data/review/<character>-phrases/` for a human decision. Dull, phone-like clips are skipped.

Human review: `python3 tools/review_server.py --host HOST` serves a light web page (MP3,
20 clips per page). Marks are saved in `data/review/marks.json` and used on the next run:
- `ok` on a phrase clip adds it to the dataset.
- `wrong` or `bad` removes the clip. A `wrong` clip also removes every clip whose voice is
  closer to it than to the character (look-alike voices).
- `ref` asks the teacher model to copy this clip (see docs/voice-teacher.md).

Pick anchors from lines the character says in person. Lines heard through a phone or a TV
speaker pull the search toward that sound.

### 3. Score style

```sh
train/dataset/run.sh score_style.py
```

For every clip: words per second, pitch movement (semitones), loudness, high-frequency
energy and `bright_hz` (the frequency below which 99% of the speech energy sits).
`energy` is the mean of robust z-scores (median and MAD, clipped to +-2.5) of the first
three; pitch movement is capped at 8 semitones because larger values are pitch-tracking
errors. Clips with `bright_hz` under 4 kHz or almost no energy above 3.6 kHz are marked
`phone`: phone calls, TV speakers and muffled mixes. They stay in the dataset but are left
out of training and references. In three seasons this flags about 30% of each character's
clips. Output: `style.csv` per dataset and the 20
most energetic clips in `data/review/<character>-energetic/`. Use those as style references
for the teacher model.

## Results so far

Three seasons (42 episodes, 23,376 utterances) at `--sim 0.5 --margin 0.08`: 68, 32 and
18 min for the three characters; 50, 21 and 14 min of that is clear (non-phone) audio.

## Known limits

- Anchors must be lines that only one character says. One wrong anchor can pull the
  centroid toward another voice. Check the printed anchor lines.
- Separation leaves faint music in some clips. Listening checks catch the worst ones.
- Very short or shouted lines are mostly dropped by the length and probability filters;
  the catchphrase path and human review bring the best of them back.
- Some characters are mixed dull in many scenes. Only the clear clips are useful.
