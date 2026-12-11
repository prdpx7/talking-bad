"""Shared helpers for the teacher scripts: paths, reference audio, test sentences, scoring."""

import csv
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

REPO = Path(__file__).resolve().parents[2]
DATASETS = REPO / "data" / "datasets"
SAMPLES = REPO / "data" / "teacher-samples"
RUNS = REPO / "data" / "teacher-runs"
MODELS = REPO / "models"

REF_SECONDS = 10.0
SENTENCES = [
    "Opening Netflix.",
    "Volume is at twenty now.",
    "Alright, I found three episodes. Playing the first one.",
    "Okay, okay, it's queued up. Let's go!",
    "I can't find that on YouTube. Try saying it another way.",
    "You want subtitles off? Done.",
]

# Loud, rough lines to test the excited style. Profanity is kept on purpose: the voice
# should say real words with the real tone, not a cleaned-up version.
EXCITED_SENTENCES = [
    "Yo, Netflix is up! Let's go, bitch!",
    "Volume's at twenty, man. Damn, that's loud!",
    "Three episodes, yo! Playing the first one right now!",
    "Oh, come on! YouTube's got nothing, man. This sucks!",
    "Subtitles off. Boom! Done, bitch!",
    "What the hell? The TV's not answering, man!",
]

def save_texts(name: str, group: str, lines: list[str]) -> None:
    """Record what each sample group says, for the review page: teacher-samples/<name>/texts.json."""
    path = SAMPLES / name / "texts.json"
    texts = json.loads(path.read_text()) if path.exists() else {}
    texts[group] = lines
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(texts, ensure_ascii=False, indent=1))


def character_sentences(name: str, style: str) -> list[str] | None:
    """Optional per-character test lines: `<style>_sentences = [...]` in data/characters.toml."""
    import tomllib
    path = REPO / "data" / "characters.toml"
    if not path.exists():
        return None
    return tomllib.loads(path.read_text()).get("character", {}).get(name, {}).get(f"{style}_sentences")


# Per style: test sentences, Chatterbox settings, and which clips make the reference.
STYLES = {
    "calm": {"sentences": SENTENCES, "settings": {"exaggeration": 0.5, "cfg_weight": 0.5}},
    "excited": {"sentences": EXCITED_SENTENCES, "settings": {"exaggeration": 1.2, "cfg_weight": 0.3}},
    # Cold: slow, flat, firm. For a menacing alter ego of a character (an alias in characters.toml).
    "cold": {"sentences": SENTENCES, "settings": {"exaggeration": 0.6, "cfg_weight": 0.6}},
}


def style_rows(rows: list[dict], style: str) -> list[dict]:
    """Real clips that show a style, from style.csv rows (clear audio only)."""
    rows = [r for r in rows if r["phone"] == "0"]
    med = {k: float(np.median([float(r[k]) for r in rows])) for k in ("rate", "pitch_st", "loud_db")}
    if style == "excited":
        return [r for r in rows if float(r["energy"]) > 0.5]
    if style == "cold":
        return [r for r in rows if float(r["rate"]) < med["rate"] and float(r["pitch_st"]) < med["pitch_st"]
                and float(r["loud_db"]) >= med["loud_db"]]
    return [r for r in rows if abs(float(r["energy"])) <= 0.5]


def rhythm(wav: np.ndarray, sr: int, text: str) -> tuple[float, float]:
    """Speech rate (words per second of voiced time) and pitch movement (semitone std, capped at 8)."""
    import librosa
    intervals = librosa.effects.split(wav, top_db=35)
    voiced = sum(e - s for s, e in intervals) / sr or len(wav) / sr
    f0, ok, _ = librosa.pyin(wav, fmin=65, fmax=500, sr=sr, frame_length=2048)
    f0 = f0[ok & ~np.isnan(f0)]
    pitch = float(np.std(12 * np.log2(f0 / np.median(f0)))) if len(f0) > 10 else 0.0
    return len(text.split()) / voiced, min(pitch, 8.0)


def rhythm_target(name: str, style: str) -> dict[str, tuple[float, float]]:
    """Median and spread of rate and pitch movement in the character's real clips of this style."""
    rows = style_rows(list(csv.DictReader(open(DATASETS / name / "style.csv"))), style)
    out = {}
    for key, cap in (("rate", 99.0), ("pitch_st", 8.0)):
        x = np.minimum([float(r[key]) for r in rows], cap)
        spread = float(np.median(np.abs(x - np.median(x))) * 1.4826)
        floor = {"rate": 0.3, "pitch_st": 0.5}[key]  # small or uniform sets give ~0 spread
        out[key] = (float(np.median(x)), max(spread, floor))
    return out


def rhythm_distance(rate: float, pitch: float, target: dict) -> float:
    """How far one output is from the character's real rhythm, in robust standard deviations."""
    return float(np.mean([abs(rate - target["rate"][0]) / target["rate"][1],
                          abs(pitch - target["pitch_st"][0]) / target["pitch_st"][1]]))


class Embedder:
    """ECAPA speaker embedding (SpeechBrain, VoxCeleb), L2-normalized."""

    def __init__(self):
        from speechbrain.inference.speaker import EncoderClassifier
        self.model = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": "cuda"},
                                                    savedir=str(MODELS / "ecapa"))

    def __call__(self, wav: np.ndarray, sr: int) -> np.ndarray:
        x = torch.from_numpy(wav.astype(np.float32))
        if sr != 16000:
            x = torchaudio.functional.resample(x, sr, 16000)
        with torch.no_grad():
            e = self.model.encode_batch(x[None].cuda()).squeeze().cpu().numpy()
        return e / np.linalg.norm(e)


class Transcriber:
    """Whisper large-v3-turbo through transformers, for word error rate."""

    def __init__(self):
        from transformers import pipeline
        self.asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo",
                            torch_dtype=torch.float16, device="cuda")

    def __call__(self, wav: np.ndarray, sr: int) -> str:
        return self.asr({"raw": wav.astype(np.float32), "sampling_rate": sr},
                        generate_kwargs={"language": "en"})["text"].strip()


def words(text: str) -> list[str]:
    """Lowercase words with digits spelled out, so "20" matches "twenty" and "alright" matches "all right"."""
    from num2words import num2words
    text = re.sub(r"\d+", lambda m: f" {num2words(int(m.group()))} ", text.lower())
    text = text.replace("alright", "all right").replace("-", " ")
    return re.sub(r"[^a-z' ]", " ", text).split()


def wer(ref: str, hyp: str) -> float:
    r, h = words(ref), words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
    return d[len(h)] / max(1, len(r))


REF_MIN_SECONDS = 2.0
REF_MIN_BRIGHT_HZ = 5000
REF_MIN_SIM = 0.60   # clip must clearly be the character (ECAPA cosine to the clean centroid)


def picked_references(name: str, style: str) -> list[Path]:
    """Clips a human marked "ref" on the review page: data/review/<name>-energetic or
    <name>-phrases count for excited, data/review/<name> for calm."""
    path = REPO / "data" / "review" / "marks.json"
    marks = json.loads(path.read_text()) if path.exists() else {}
    out = []
    for key, value in sorted(marks.items()):
        parts = key.split("/")
        if value != "ref" or parts[0] != "clip" or len(parts) != 3 or parts[1].split("-")[0] != name:
            continue
        excited = parts[1] != name
        if excited == (style == "excited") and (REPO / "data" / "review" / parts[1] / parts[2]).exists():
            out.append(REPO / "data" / "review" / parts[1] / parts[2])
    return out


def reference_pool(name: str, style: str, embed: "Embedder | None" = None, limit: int = 60) -> list[Path]:
    """Dataset clips that may go into a reference, best first.

    Clear (non-phone), at least 2 s long, bright, and, when `embed` is given, confidently the
    character's voice. excited: most energetic first, louder than the median only.
    calm: closest to the character's average energy first.
    """
    rows = list(csv.DictReader(open(DATASETS / name / "style.csv")))
    median_loud = float(np.median([float(r["loud_db"]) for r in rows]))
    if style == "cold":
        rows = style_rows(rows, "cold")
    rows = [r for r in rows if r["phone"] == "0" and float(r["seconds"]) >= REF_MIN_SECONDS
            and int(r.get("bright_hz", 99999)) >= REF_MIN_BRIGHT_HZ]
    if style == "excited":
        rows = [r for r in rows if float(r["loud_db"]) >= median_loud]
        rows.sort(key=lambda r: -float(r["energy"]))
    elif style == "cold":
        rows.sort(key=lambda r: float(r["rate"]) + float(r["pitch_st"]))  # slowest and flattest first
    else:
        rows.sort(key=lambda r: abs(float(r["energy"])))
    centroid = held_out(embed, name, set())[0] if embed is not None else None
    out = []
    for r in rows:
        f = DATASETS / name / "wavs" / f"{r['id']}.wav"
        if centroid is not None and float(embed(*sf.read(f, dtype="float32")) @ centroid) < REF_MIN_SIM:
            continue
        out.append(f)
        if len(out) >= limit:
            break
    return out


def write_reference(name: str, style: str, files: list[Path]) -> tuple[Path, set[str]]:
    """Joins clips (in order, up to ~10 s) into data/teacher-samples/<name>/reference-<style>.wav."""
    parts, used, total, sr = [], set(), 0.0, 22050
    for f in files:
        wav, sr = sf.read(f, dtype="float32")
        parts += [wav, np.zeros(int(0.3 * sr), np.float32)]
        used.add(f.stem)
        total += len(wav) / sr
        if total >= REF_SECONDS:
            break
    out = SAMPLES / name
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"reference-{style}.wav"
    sf.write(path, np.concatenate(parts), sr)
    return path, used


def chosen_file(name: str, style: str) -> Path:
    """Clip list saved by pick_reference.py."""
    return SAMPLES / name / f"reference-{style}.txt"


def build_reference(name: str, style: str = "excited", embed: "Embedder | None" = None) -> tuple[Path, set[str]]:
    """Reference audio for one style. Order of preference: clips a human marked "ref",
    the clip set chosen by pick_reference.py, then reference_pool()."""
    picked = picked_references(name, style)
    chosen = chosen_file(name, style)
    if not picked and chosen.exists():
        files = [REPO / line for line in chosen.read_text().split()]
        if all(f.exists() for f in files):
            return write_reference(name, style, files)
    return write_reference(name, style, picked + reference_pool(name, style, embed))


def held_out(embed: Embedder, name: str, exclude: set[str], n: int = 60) -> tuple[np.ndarray, list[np.ndarray]]:
    """Centroid and embeddings of up to n clear (non-phone) real clips that are not in the reference."""
    clean = {r["id"] for r in csv.DictReader(open(DATASETS / name / "style.csv")) if r["phone"] == "0"}
    ids = sorted(i for i in clean if i not in exclude)  # compare against clear audio only
    ids = ids[:: max(1, len(ids) // n)][:n]
    embs = [embed(*sf.read(DATASETS / name / "wavs" / f"{i}.wav", dtype="float32")) for i in ids]
    c = np.mean(embs, 0)
    return c / np.linalg.norm(c), embs
