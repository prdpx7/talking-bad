"""Paths and settings shared by the pipeline scripts.

Override locations with environment variables:
  TVV_DATA        generated data (default: <repo>/data)
  TVV_MODELS      downloaded models (default: <repo>/models)
  TVV_CHARACTERS  character config (default: $TVV_DATA/characters.toml)
"""

import os
import tomllib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("TVV_DATA", REPO / "data"))
MODELS = Path(os.environ.get("TVV_MODELS", REPO / "models"))

WORK = DATA / "work"          # per-episode dialogue audio and transcripts
DATASETS = DATA / "datasets"  # one folder per character, LJSpeech layout
REVIEW = DATA / "review"      # small clip samples for listening checks

SAMPLE_RATE = 22050  # dataset audio rate; Piper trains at 22.05 kHz
DULL_HZ = 4000       # bright_hz below this sounds like a phone or a speaker to a listener


def bright_hz(clip: np.ndarray, sr: int = SAMPLE_RATE) -> int:
    """Frequency below which 99% of the speech energy sits (louder half of the frames).

    Dull or phone-like audio (a phone call, a TV speaker, a muffled mix) is low;
    clear close-mic speech is high (often 6-8 kHz).
    """
    n = 1024
    if len(clip) < 2 * n:
        return 0
    frames = np.lib.stride_tricks.sliding_window_view(clip, n)[::256] * np.hanning(n)
    spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    energy = spec.sum(1)
    ltas = spec[energy >= np.percentile(energy, 50)].mean(0)
    freqs = np.fft.rfftfreq(n, 1 / sr)
    return int(freqs[np.searchsorted(np.cumsum(ltas) / ltas.sum(), 0.99)])


def load_characters() -> dict[str, dict]:
    path = Path(os.environ.get("TVV_CHARACTERS", DATA / "characters.toml"))
    if not path.exists():
        raise SystemExit(f"{path} not found. Copy train/dataset/characters.example.toml there and edit it.")
    with open(path, "rb") as f:
        return tomllib.load(f)["character"]
