"""Scores speech-to-text models on the labelled real test set (data/testset/real.jsonl): word error rate,
exact transcripts, and how often the persona name comes out right (brain.pick_persona on the transcript).

Run: cd voice/teacher && uv run ../speech/bench_real.py MODEL [MODEL ...] [--prompt]
MODEL: a Hugging Face id or local folder of a Whisper or Moonshine model. --prompt gives Whisper the
persona and app names as a decoder prompt (whisper.cpp --prompt does the same on the Pi).
Appends one JSON line per model to data/speech/bench-real.jsonl.
"""
import argparse
import json
import re
import sys
import time
import tomllib
from pathlib import Path

import soundfile as sf
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "server"))
import brain  # noqa: E402


def words(t: str) -> list[str]:
    t = t.lower().replace("-", " ")
    return re.sub(r"[^a-z0-9' ]", " ", t).split()


def wer(ref: str, hyp: str) -> tuple[int, int]:
    r, h = words(ref), words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)], len(r)


class Model:
    def __init__(self, name: str, prompt: str = ""):
        from transformers import AutoProcessor
        self.proc = AutoProcessor.from_pretrained(name)
        self.moon = "moonshine" in name.lower() or "moon-" in name.lower()
        if self.moon:
            from transformers import MoonshineForConditionalGeneration as M
        else:
            from transformers import WhisperForConditionalGeneration as M
        self.m = M.from_pretrained(name, dtype=torch.float32).cuda().eval()
        self.prompt_ids = None
        if prompt and not self.moon:
            self.prompt_ids = torch.tensor(self.proc.get_prompt_ids(prompt), device="cuda")
        self.multi = not self.moon and not name.endswith(".en") and getattr(self.m.generation_config, "is_multilingual", False)

    @torch.no_grad()
    def __call__(self, wav) -> str:
        if self.moon:
            inp = self.proc(wav, sampling_rate=16000, return_tensors="pt").to("cuda")
            out = self.m.generate(**inp, max_new_tokens=60)
            return self.proc.batch_decode(out, skip_special_tokens=True)[0].strip()
        feats = self.proc(wav, sampling_rate=16000, return_tensors="pt").input_features.cuda()
        kw = {"max_new_tokens": 80}
        if self.multi:
            kw.update(language="en", task="transcribe")
        if self.prompt_ids is not None:
            kw["prompt_ids"] = self.prompt_ids
        out = self.m.generate(feats, **kw)
        text = self.proc.batch_decode(out, skip_special_tokens=True)[0].strip()
        if self.prompt_ids is not None:  # the decoded text starts with the prompt
            p = self.proc.decode(self.prompt_ids, skip_special_tokens=True).strip()
            text = text[len(p):].strip() if text.startswith(p) else text
        return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--prompt", action="store_true")
    ap.add_argument("--set", default="real", help="data/testset/<set>.jsonl: real (default) or hinglish")
    a = ap.parse_args()
    rows = [json.loads(x) for x in open(REPO / "data" / "testset" / f"{a.set}.jsonl")]
    cfg = tomllib.load(open(REPO / "data" / "personas.toml", "rb"))
    mind = brain.Brain(cfg, "http://unused")
    names = sorted({n.title() for p in cfg["persona"].values() for n in p["names"][:2]})
    prompt = ("Hey " + ", ".join(names) + ". Netflix, JioHotstar, YouTube, Prime Video. volume kam karo, "
              "kholo, lagao, chala do.") if a.prompt else ""
    for name in a.models:
        m = Model(name, prompt)
        errs = tot = exact = pok = pn = 0
        t0 = time.time()
        out = []
        for r in rows:
            wav, sr = sf.read(REPO / r["clip"], dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(1)
            if sr != 16000:
                import librosa
                wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
            hyp = m(wav)
            e, n = wer(r["text"], hyp)
            errs, tot, exact = errs + e, tot + n, exact + (e == 0)
            if "persona" in r:
                want = mind.default if r["persona"] == "default" else r["persona"]
                pok += mind.pick_persona(hyp)[0] == want
                pn += 1
            out.append({"clip": r["clip"], "hyp": hyp})
        row = {"model": name, "set": a.set, "prompt": bool(prompt), "wer": round(errs / tot, 3), "exact": exact, "n": len(rows),
               "persona": f"{pok}/{pn}", "seconds": round(time.time() - t0, 1), "time": time.strftime("%F %T")}
        with open(REPO / "data" / "speech" / "bench-real.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        tag = re.sub(r"[^A-Za-z0-9]+", "_", name)[-40:] + ("-prompt" if prompt else "") + ("" if a.set == "real" else f"-{a.set}")
        (REPO / "data" / "speech" / f"hyp-real-{tag}.json").write_text(json.dumps(out, indent=0, ensure_ascii=False))
        print(f"{a.set:8} {name:50} prompt={bool(prompt)!s:5} WER {row['wer']:.1%}  exact {exact}/{len(rows)}  persona {row['persona']}",
              flush=True)
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
