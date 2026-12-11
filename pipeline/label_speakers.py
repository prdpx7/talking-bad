"""Step 2: find each character's clean utterances by voice.

Usage: run.sh label_speakers.py [--sim 0.55] [--margin 0.10] [--dry-run]

Reads data/work/*/ from step 1 and the characters in data/characters.toml. Writes:
  data/datasets/<character>/wavs/*.wav     22.05 kHz mono 16-bit clips
  data/datasets/<character>/metadata.csv   LJSpeech format: id|text
  data/review/<character>/                 20 random clips + list.txt, for a listening check
  data/review/<character>-phrases/         catchphrase clips that need a human ok (see below)
  data/work/utterances.npz                 cache of utterances and speaker embeddings

How it works:
  1. Split each Whisper segment into utterances where words are more than 0.5 s apart.
  2. Compute an ECAPA speaker embedding (a voice fingerprint) for every utterance.
  3. Anchors: utterances whose text matches the character's anchor patterns.
  4. Self-training: start from the anchors' mean embedding, take utterances that are similar
     to it and clearly closer to it than to any other character, rebuild the mean from the
     most confident ones, repeat.
  5. Drop clips where any 1.5 s window stops matching (a second voice inside the clip).

Catchphrases: shouted or very short lines ("Yeah, science!") often fail the filters above.
Lines that match a character's `phrases` patterns get a looser check (shorter clips, lower
similarity, no word-probability filter) and go to data/review/<character>-phrases/ instead
of the dataset (dull, phone-like clips are skipped). Clips marked "ok" there (tools/review_server.py) join the dataset next run.

Human marks from data/review/marks.json also: drop clips marked "wrong" or "bad", and drop
any clip whose voice is closer to a "wrong" clip than to the character (look-alike voices).

--sim and --margin trade dataset size against accuracy. --dry-run prints the expected
size for several settings and writes nothing.
"""

import argparse
import csv
import json
import random
import re
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from speechbrain.inference.speaker import EncoderClassifier

from common import DATASETS, DULL_HZ, MODELS, REVIEW, SAMPLE_RATE, WORK, bright_hz, load_characters

WORD_GAP = 0.5            # seconds between words that starts a new utterance
MIN_SECONDS, MAX_SECONDS = 1.5, 12.0
MIN_WORD_PROB = 0.6       # mean Whisper word probability; filters mumbles and mis-hearings
WINDOW_SIM = 0.40         # every 1.5 s window of a clip must still match the character
REVIEW_CLIPS = 20
PHRASE_SIM, PHRASE_MARGIN = 0.25, 0.05   # looser check for catchphrase lines
PHRASE_MIN_SECONDS = 0.4
PHRASE_CLIPS = 150


class Embedder:
    def __init__(self):
        self.model = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": "cuda"},
                                                    savedir=str(MODELS / "ecapa"))
        self.resample = torchaudio.transforms.Resample(SAMPLE_RATE, 16000)

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            e = self.model.encode_batch(self.resample(torch.from_numpy(audio))[None].cuda()).squeeze().cpu().numpy()
        return e / np.linalg.norm(e)


def split_utterances(words_json: Path):
    for seg in json.loads(words_json.read_text()):
        cur = []
        for w in seg["words"]:
            if cur and w["start"] - cur[-1]["end"] > WORD_GAP:
                yield cur
                cur = []
            cur.append(w)
        if cur:
            yield cur


def load_or_build_cache(embed: Embedder) -> tuple[list, np.ndarray]:
    """Returns rows (episode, start, end, text, mean word prob) and their embeddings."""
    cache = WORK / "utterances.npz"
    episodes = sorted(p.name for p in WORK.iterdir() if (p / "words.json").exists())
    if cache.exists():
        c = np.load(cache, allow_pickle=True)
        if list(c["episodes"]) == episodes:
            return list(c["rows"]), c["emb"]
    rows, embs = [], []
    for ep in episodes:
        audio = sf.read(WORK / ep / "vocals.flac", dtype="float32")[0]
        for ws in split_utterances(WORK / ep / "words.json"):
            start, end = max(0.0, ws[0]["start"] - 0.05), ws[-1]["end"] + 0.15
            if end - start < 0.6:
                continue
            rows.append((ep, start, end, "".join(w["word"] for w in ws).strip(), float(np.mean([w["p"] for w in ws]))))
            embs.append(embed(audio[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)]))
        print(f"embedded {ep}: {len(rows)} utterances so far", flush=True)
    emb = np.stack(embs)
    np.savez(cache, episodes=np.array(episodes), rows=np.array(rows, dtype=object), emb=emb)
    return rows, emb


def centroid(emb: np.ndarray, idx) -> np.ndarray:
    c = emb[idx].mean(0)
    return c / np.linalg.norm(c)


def self_train(emb, anchors, others, sim, margin, rounds=4, top=300) -> np.ndarray:
    """Refine a character's centroid from its anchors. `others`: centroids of the other characters (k x d)."""
    c = centroid(emb, anchors)
    for _ in range(rounds):
        s = emb @ c
        ok = s > sim
        if len(others):
            ok &= s - (emb @ others.T).max(1) > margin
        best = np.argsort(-np.where(ok, s, -1))[:min(top, int(ok.sum()))]
        if len(best) < 5:
            break
        c = centroid(emb, best)
    return c


def find_centroids(emb, anchors: dict, sim, margin) -> dict:
    names = list(anchors)
    # Pass 1: each character alone. Pass 2: each against the others' pass-1 centroids.
    first = {n: self_train(emb, anchors[n], np.empty((0, emb.shape[1])), sim, margin) for n in names}
    return {n: self_train(emb, anchors[n], np.stack([first[o] for o in names if o != n] or [np.zeros(emb.shape[1])]),
                          sim, margin) for n in names}


def candidates(rows, emb, cents: dict, name: str, sim, margin) -> list[int]:
    s = emb @ cents[name]
    others = [cents[o] for o in cents if o != name]
    m = s - (emb @ np.stack(others).T).max(1) if others else np.full_like(s, np.inf)
    picked = []
    for i in np.argsort(-s):
        if s[i] <= sim:
            break
        ep, start, end, text, p = rows[i]
        if m[i] > margin and MIN_SECONDS <= end - start <= MAX_SECONDS and p >= MIN_WORD_PROB and re.search(r"[a-z]", text, re.I):
            picked.append(int(i))
    return picked


def windows_match(embed: Embedder, audio, start, end, cent) -> bool:
    t = start
    while end - start >= 3.0 and t + 1.5 <= end:
        if float(embed(audio[int(t * SAMPLE_RATE):int((t + 1.5) * SAMPLE_RATE)]) @ cent) < WINDOW_SIM:
            return False
        t += 1.5
    return True


def uncensor(text: str) -> str:
    """Whisper sometimes writes swear words as f***; the voice must learn the real word."""
    return re.sub(r"\bf\*{2,}", "fuck", re.sub(r"\bs\*{2,}", "shit", text, flags=re.I), flags=re.I)


def uid_of(row) -> str:
    return f"{row[0]}_{int(row[1] * 100):06d}"


def load_marks() -> dict[str, str]:
    """Marks from the review page, keyed by clip id: ok, wrong or bad."""
    path = REVIEW / "marks.json"
    marks = json.loads(path.read_text()) if path.exists() else {}
    out = {}
    for key, value in marks.items():
        parts = key.split("/")
        if parts[0] == "clip" and len(parts) == 3:
            out[(parts[1].split("-")[0], parts[2].removesuffix(".wav"))] = value
    return out


def phrase_candidates(rows, emb, cents: dict, name: str, patterns: list[str], taken: set[int]) -> list[int]:
    s = emb @ cents[name]
    others = [cents[o] for o in cents if o != name]
    m = s - (emb @ np.stack(others).T).max(1) if others else np.full_like(s, np.inf)
    picked = [i for i, (ep, start, end, text, _) in enumerate(rows)
              if i not in taken and s[i] >= PHRASE_SIM and m[i] >= PHRASE_MARGIN
              and PHRASE_MIN_SECONDS <= end - start <= MAX_SECONDS
              and any(re.search(p, text, re.I) for p in patterns)]
    return sorted(picked, key=lambda i: -s[i])[:PHRASE_CLIPS]


def write_clip(path: Path, audio, start, end) -> None:
    clip = audio[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)]
    sf.write(path, clip / max(1e-4, np.abs(clip).max()) * 0.9, SAMPLE_RATE, subtype="PCM_16")


def write_dataset(name, picked, rows, emb, cent, embed, phrases: list[int], marks: dict) -> None:
    mine = {uid: v for (char, uid), v in marks.items() if char == name}
    wrong = [i for i, r in enumerate(rows) if mine.get(uid_of(r)) == "wrong"]
    approved = [i for i in phrases if mine.get(uid_of(rows[i])) in ("ok", "ref")]
    before = len(picked)
    picked = [i for i in picked if mine.get(uid_of(rows[i])) not in ("wrong", "bad")]
    if wrong:
        near_wrong = (emb[picked] @ emb[wrong].T).max(1) if picked else np.empty(0)
        picked = [i for i, w in zip(picked, near_wrong) if w <= float(emb[i] @ cent)]
    removed = before - len(picked)

    out = DATASETS / name
    shutil.rmtree(out, ignore_errors=True)
    (out / "wavs").mkdir(parents=True)
    audio_by_ep, kept, seconds, mixed = {}, [], 0.0, 0

    def audio_of(ep):
        if ep not in audio_by_ep:
            audio_by_ep[ep] = sf.read(WORK / ep / "vocals.flac", dtype="float32")[0]
        return audio_by_ep[ep]

    for i in picked + approved:
        ep, start, end, text, _ = rows[i]
        if i not in approved and not windows_match(embed, audio_of(ep), start, end, cent):
            mixed += 1
            continue
        uid = uid_of(rows[i])
        write_clip(out / "wavs" / f"{uid}.wav", audio_of(ep), start, end)
        kept.append((uid, text, float(emb[i] @ cent)))
        seconds += end - start
    with open(out / "metadata.csv", "w", newline="") as f:
        writer = csv.writer(f, delimiter="|", quoting=csv.QUOTE_NONE, escapechar="\\")
        writer.writerows((uid, text) for uid, text, _ in sorted(kept))

    review = REVIEW / name
    shutil.rmtree(review, ignore_errors=True)
    review.mkdir(parents=True)
    with open(review / "list.txt", "w") as f:
        for uid, text, s in sorted(random.Random(0).sample(kept, min(REVIEW_CLIPS, len(kept)))):
            shutil.copy(out / "wavs" / f"{uid}.wav", review)
            f.write(f"{uid}.wav  sim={s:.2f}  {text}\n")

    dull = 0
    if phrases:
        review = REVIEW / f"{name}-phrases"
        shutil.rmtree(review, ignore_errors=True)
        review.mkdir(parents=True)
        with open(review / "list.txt", "w") as f:
            for i in phrases:
                ep, start, end, text, _ = rows[i]
                if bright_hz(audio_of(ep)[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)]) < DULL_HZ:
                    dull += 1
                    continue
                write_clip(review / f"{uid_of(rows[i])}.wav", audio_of(ep), start, end)
                f.write(f"{uid_of(rows[i])}.wav  sim={float(emb[i] @ cent):.2f}  {text}\n")
    print(f"{name}: {len(kept)} clips, {seconds / 60:.1f} min ({mixed} dropped as mixed voices, "
          f"{removed} by review marks, {len(approved)} approved catchphrases, {len(phrases) - dull} phrase clips to review, {dull} dull ones skipped)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sim", type=float, default=0.55, help="min cosine similarity to the character (default 0.55)")
    ap.add_argument("--margin", type=float, default=0.10, help="min lead over the closest other character (default 0.10)")
    ap.add_argument("--dry-run", action="store_true", help="print expected sizes for several settings, write nothing")
    args = ap.parse_args()

    characters = load_characters()
    embed = Embedder()
    rows, emb = load_or_build_cache(embed)
    rows = [(ep, start, end, uncensor(text), p) for ep, start, end, text, p in rows]
    texts = [r[3] for r in rows]
    print(f"{len(rows)} utterances from {len({r[0] for r in rows})} episodes")

    anchors = {}
    for name, cfg in characters.items():
        anchors[name] = [i for i, t in enumerate(texts) if any(re.search(p, t, re.I) for p in cfg["anchors"])]
        print(f"{name}: {len(anchors[name])} anchor lines, e.g. {[texts[i] for i in anchors[name][:3]]}")
        if not anchors[name]:
            raise SystemExit(f"{name}: no anchor matched; edit its anchors in characters.toml")

    if args.dry_run:
        print("expected size before the mixed-voice check (it usually drops about 25%):")
        for sim, margin in [(0.55, 0.10), (0.50, 0.08), (0.45, 0.05), (0.40, 0.05)]:
            cents = find_centroids(emb, anchors, sim, margin)
            sizes = []
            for name in characters:
                picked = candidates(rows, emb, cents, name, sim, margin)
                sizes.append(f"{name} {len(picked)} clips {sum(rows[i][2] - rows[i][1] for i in picked) / 60:.1f} min")
            print(f"  --sim {sim} --margin {margin}: " + ", ".join(sizes))
        return

    cents = find_centroids(emb, anchors, args.sim, args.margin)
    marks = load_marks()
    for name, cfg in characters.items():
        picked = candidates(rows, emb, cents, name, args.sim, args.margin)
        phrases = phrase_candidates(rows, emb, cents, name, cfg.get("phrases", []), set(picked))
        write_dataset(name, picked, rows, emb, cents[name], embed, phrases, marks)


if __name__ == "__main__":
    main()
