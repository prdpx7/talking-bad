"""Step 1: extract dialogue audio and a word-level transcript from each episode.

Usage: run.sh extract_dialogue.py EPISODE [EPISODE ...]

Episode file names must contain sNNeNN (for example "show s04e06 720p.mkv").
For each episode it writes data/work/<sNNeNN>/:
  vocals.flac  dialogue only, mono 22.05 kHz (music and effects removed with BS-RoFormer)
  words.json   Whisper large-v3 segments with per-word timestamps and probabilities

Finished episodes are skipped, so the command can be re-run after an interruption.
Run one process at a time: separation already uses the whole GPU.
"""

import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from audio_separator.separator import Separator
from faster_whisper import WhisperModel

from common import MODELS, SAMPLE_RATE, WORK

SEPARATION_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
# overlap 2 instead of the default 8: about 2x faster, no audible loss for speech.
SEPARATION_PARAMS = {"segment_size": 256, "override_model_segment_size": False,
                     "batch_size": 8, "overlap": 2, "pitch_shift": 0}
WHISPER_MODEL = "large-v3"


def episode_id(path: Path) -> str:
    m = re.search(r"s(\d\d)e(\d\d)", path.name, re.I)
    if not m:
        raise SystemExit(f"no sNNeNN in file name: {path.name}")
    return f"s{m.group(1)}e{m.group(2)}".lower()


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def read_16k_mono(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768


class Extractor:
    def __init__(self):
        self._separator = None
        self._whisper = None

    def separator(self) -> Separator:
        if self._separator is None:
            self._separator = Separator(output_format="FLAC", output_single_stem="Vocals",
                                        model_file_dir=str(MODELS / "separation"), mdxc_params=SEPARATION_PARAMS)
            self._separator.load_model(model_filename=SEPARATION_MODEL)
        return self._separator

    def whisper(self) -> WhisperModel:
        if self._whisper is None:
            self._whisper = WhisperModel(WHISPER_MODEL, device="cuda", compute_type="float16")
        return self._whisper

    def separate(self, episode: Path, out: Path) -> None:
        """Writes out/vocals.flac. Full-length temporary WAVs are deleted afterwards."""
        sep = self.separator()
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            tmp = Path(tmp)
            mix = tmp / "mix.wav"
            ffmpeg("-i", str(episode), "-map", "0:a:0", "-ac", "2", "-ar", "44100", str(mix))
            sep.output_dir = sep.model_instance.output_dir = str(tmp)
            stem = Path(sep.separate(str(mix))[0])
            stem = stem if stem.is_absolute() else tmp / stem
            ffmpeg("-i", str(stem), "-ac", "1", "-ar", str(SAMPLE_RATE), "-sample_fmt", "s16", str(out / "vocals.flac"))

    def transcribe(self, out: Path) -> int:
        segments, _ = self.whisper().transcribe(read_16k_mono(out / "vocals.flac"), language="en",
                                                word_timestamps=True, vad_filter=True,
                                                condition_on_previous_text=False, beam_size=5)
        result = [{"start": s.start, "end": s.end, "text": s.text.strip(),
                   "words": [{"start": w.start, "end": w.end, "word": w.word, "p": w.probability} for w in s.words]}
                  for s in segments]
        (out / "words.json").write_text(json.dumps(result))
        return len(result)


def main(episodes: list[Path]) -> None:
    if not episodes:
        raise SystemExit(__doc__)
    WORK.mkdir(parents=True, exist_ok=True)
    ex = Extractor()
    for episode in episodes:
        eid = episode_id(episode)
        out = WORK / eid
        if (out / "words.json").exists():
            print(f"{eid}: already done", flush=True)
            continue
        out.mkdir(exist_ok=True)
        t0 = time.time()
        if not (out / "vocals.flac").exists():
            ex.separate(episode, out)
        t1 = time.time()
        n = ex.transcribe(out)
        print(f"{eid}: separation {t1 - t0:.0f}s, transcription {time.time() - t1:.0f}s, {n} segments", flush=True)


if __name__ == "__main__":
    main([Path(p) for p in sys.argv[1:]])
