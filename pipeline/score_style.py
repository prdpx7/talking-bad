"""Step 3: score how energetic each clip sounds and flag telephone audio.

Usage: run.sh score_style.py [CHARACTER ...]   (default: every dataset in data/datasets)

For each clip in data/datasets/<character>/ it measures:
  rate       words per second
  pitch_st   pitch movement: standard deviation of the pitch in semitones
  loud_db    loudness in dBFS, from the original (not normalized) dialogue track
  hf_db      energy above 3.6 kHz relative to 300-3400 Hz; telephone audio has almost none
  bright_hz  frequency below which 99% of the speech energy sits; dull or phone-like audio
             (a phone call, a TV speaker, a muffled mix) is low, clear close-mic speech is high
Writes:
  data/datasets/<character>/style.csv   all measurements plus `energy` (mean z-score of
                                        rate, pitch_st, loud_db) and `phone` (1 = telephone
                                        or dull audio: hf_db or bright_hz too low)
  data/review/<character>-energetic/    the 20 most energetic non-phone clips, for listening

Use the energetic clips as style references for the teacher TTS model.
"""

import csv
import shutil
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from common import DATASETS, DULL_HZ, REVIEW, SAMPLE_RATE, WORK, bright_hz

PHONE_HF_DB = -24.0  # below this the clip is band-limited like a phone line (dataset median is about -10)
REVIEW_CLIPS = 20


def measure(clip: np.ndarray, raw: np.ndarray, words: int) -> dict:
    seconds = len(clip) / SAMPLE_RATE
    f0, voiced, _ = librosa.pyin(clip, fmin=65, fmax=500, sr=SAMPLE_RATE, frame_length=1024)
    f0 = f0[voiced & ~np.isnan(f0)]
    pitch_st = float(np.std(12 * np.log2(f0 / np.median(f0)))) if len(f0) > 10 else 0.0
    frames = librosa.feature.rms(y=raw, frame_length=1024, hop_length=256)[0]
    speech = frames[frames > np.percentile(frames, 30)]
    loud_db = float(20 * np.log10(np.mean(speech) + 1e-9))
    spec = np.abs(librosa.stft(clip, n_fft=1024)) ** 2
    freqs = librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=1024)
    band = spec[(freqs >= 300) & (freqs <= 3400)].sum()
    high = spec[(freqs >= 3600) & (freqs <= 8000)].sum()
    return {"seconds": round(seconds, 2), "rate": round(words / seconds, 2), "pitch_st": round(pitch_st, 2),
            "loud_db": round(loud_db, 1), "hf_db": round(float(10 * np.log10(high / (band + 1e-12) + 1e-12)), 1),
            "bright_hz": bright_hz(clip)}


def zscore(x: np.ndarray) -> np.ndarray:
    """Robust z-score (median and MAD), clipped to +-2.5 so one bad measurement cannot dominate."""
    mad = np.median(np.abs(x - np.median(x))) * 1.4826 + 1e-9
    return np.clip((x - np.median(x)) / mad, -2.5, 2.5)


def score(name: str) -> None:
    ds = DATASETS / name
    lines = [line.rstrip("\n").split("|", 1) for line in open(ds / "metadata.csv")]
    raw_by_ep, rows = {}, []
    for uid, text in lines:
        clip, _ = sf.read(ds / "wavs" / f"{uid}.wav", dtype="float32")
        ep, start_cs = uid.rsplit("_", 1)
        if ep not in raw_by_ep:
            raw_by_ep[ep] = sf.read(WORK / ep / "vocals.flac", dtype="float32")[0]
        start = int(start_cs) / 100
        raw = raw_by_ep[ep][int(start * SAMPLE_RATE):int(start * SAMPLE_RATE) + len(clip)]
        rows.append({"id": uid, **measure(clip, raw, len(text.split())), "text": text})

    phone = np.array([r["hf_db"] < PHONE_HF_DB or r["bright_hz"] < DULL_HZ for r in rows])
    # pitch_st above ~8 semitones is almost always a pitch-tracking octave error
    feats = np.array([[r["rate"], min(r["pitch_st"], 8.0), r["loud_db"]] for r in rows])
    energy = np.mean([zscore(feats[:, k]) for k in range(3)], axis=0)
    for r, e, p in zip(rows, energy, phone):
        r["energy"], r["phone"] = round(float(e), 2), int(p)
    rows.sort(key=lambda r: -r["energy"])

    with open(ds / "style.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "energy", "phone", "seconds", "rate", "pitch_st", "loud_db", "hf_db", "bright_hz", "text"])
        w.writeheader()
        w.writerows(rows)

    review = REVIEW / f"{name}-energetic"
    shutil.rmtree(review, ignore_errors=True)
    review.mkdir(parents=True)
    top = [r for r in rows if not r["phone"]][:REVIEW_CLIPS]
    with open(review / "list.txt", "w") as f:
        for r in top:
            shutil.copy(ds / "wavs" / f"{r['id']}.wav", review)
            f.write(f"{r['id']}.wav  energy={r['energy']:+.2f}  rate={r['rate']}/s  pitch={r['pitch_st']}st  {r['text']}\n")
    print(f"{name}: {len(rows)} clips scored, {int(phone.sum())} telephone or dull clips, "
          f"{sum(r['energy'] > 0.5 for r in rows if not r['phone'])} clearly energetic (energy > 0.5)")


def main(names: list[str]) -> None:
    for name in names or sorted(p.name for p in DATASETS.iterdir() if (p / "metadata.csv").exists()):
        score(name)


if __name__ == "__main__":
    main(sys.argv[1:])
