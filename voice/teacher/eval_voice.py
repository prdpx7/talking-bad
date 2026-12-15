"""Scores recorded household commands end to end: speech-to-text, clean-up, brain, checks.

Cases: data/voice-samples/<rec>/cases.tsv (segments, expected actions, app, query, screen, reference
text); audio: segNN.wav next to it (16 kHz mono). Speech-to-text runs once per method and is cached
in heard-<method>.json, so many brains can be scored on the same transcripts.

Run: cd voice/teacher && uv run eval_voice.py --llm http://127.0.0.1:8802/v1 [--stt whisper-hint]
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_server as ls  # noqa: E402

SAMPLES = ls.REPO / "data" / "voice-samples"
# Tool groups the household actually has: no room lights, AC or fan yet.
HOUSE_TOOLS = ["apps", "search", "volume", "nav", "playback", "web", "tv_picture", "media", "computer", "timer"]


def load_cases(rec: str) -> list[dict]:
    rows = [r for r in csv.reader(open(SAMPLES / rec / "cases.tsv"), delimiter="\t") if r and not r[0].startswith("#")]
    return [{"segs": [int(x) for x in r[0].split(",")], "actions": r[1].split("|"), "app": r[2], "query": r[3].lower(),
             "screen": r[4], "said": r[5]} for r in rows]


def case_audio(rec: str, segs: list[int]) -> np.ndarray:
    return np.concatenate([sf.read(SAMPLES / rec / f"seg{s:02d}.wav", dtype="float32")[0] for s in segs])


HINT_WORDS = ("volume kam kar, awaaz badhao, khol, kholo, laga, chala, click kar, neeche, upar, aage, peeche, ruko, "
              "band kar, dhundo, search kar, bhai, yaar.")


def vocabulary_hint() -> str:
    cfg = ls.load_personas()
    names = sorted({n for p in cfg["persona"].values() for n in p["names"][:2]})
    return ", ".join(names) + ". " + ", ".join(ls.APP_NAMES.values()) + ". " + HINT_WORDS


def whisper(language: str = "en", hint: bool = True, adapter: str = "", task: str = "transcribe"):
    """Whisper turbo (or a fine-tuned LoRA from data/speech/models/<adapter>), optional vocabulary prompt."""
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    base = "openai/whisper-large-v3-turbo"
    if adapter:
        folder = ls.REPO / "data" / "speech" / "models" / adapter
        base = (folder / "base.txt").read_text().strip()
    proc = WhisperProcessor.from_pretrained(base)
    model = WhisperForConditionalGeneration.from_pretrained(base, torch_dtype=torch.float16).to("cuda")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(folder)).merge_and_unload()
    text_hint = vocabulary_hint() if hint else ""
    ids = proc.get_prompt_ids(text_hint, return_tensors="pt").to("cuda") if hint else None

    def stt(audio: np.ndarray) -> str:
        feats = proc(audio, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.float16)
        kw = {"language": language, "task": task, "max_new_tokens": 120}
        if ids is not None:
            kw["prompt_ids"] = ids
        out = proc.batch_decode(model.generate(feats, **kw), skip_special_tokens=True)[0].strip()
        return out[len(text_hint):].strip() if text_hint and out.startswith(text_hint) else out
    return stt


def moonshine(name: str):
    """Moonshine: a model id (UsefulSensors/moonshine-base) or a fine-tune in data/speech/models/<name>."""
    import torch
    from transformers import AutoProcessor, MoonshineForConditionalGeneration
    folder = ls.REPO / "data" / "speech" / "models" / name
    path = str(folder) if folder.exists() else name
    proc = AutoProcessor.from_pretrained(path)
    model = MoonshineForConditionalGeneration.from_pretrained(path).to("cuda").eval()

    def stt(audio: np.ndarray) -> str:
        inp = proc(audio, sampling_rate=16000, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            ids = model.generate(**inp, max_new_tokens=int(len(audio) / 16000 * 8) + 10)
        return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
    return stt


def moonshine_onnx(name: str, int8: bool):
    """The Pi's speech-to-text: an ONNX export in data/speech/onnx/<name> run by server/moonshine_onnx.py."""
    import sys
    sys.path.insert(0, str(ls.REPO / "server"))
    from moonshine_onnx import Moonshine
    return Moonshine(str(ls.REPO / "data" / "speech" / "onnx" / name), int8=int8)


def llama_audio(url: str, hint: bool = False):
    """A llama-server model with audio input (for example Gemma 4 E2B with its mmproj), asked for a transcript."""
    import base64
    import io
    import urllib.request
    prompt = ("Transcribe this spoken command exactly as said. The speaker mixes Hindi and English. Write Hindi words "
              "in Latin letters (romanized Hinglish, like 'volume kam kar'). Output only the transcript.")
    if hint:
        prompt += " Words you may hear: " + vocabulary_hint()

    def stt(audio: np.ndarray) -> str:
        buf = io.BytesIO()
        sf.write(buf, audio, 16000, format="WAV", subtype="PCM_16")
        content = [{"type": "text", "text": prompt},
                   {"type": "input_audio", "input_audio": {"data": base64.b64encode(buf.getvalue()).decode(), "format": "wav"}}]
        body = {"model": "x", "messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": 80}
        req = urllib.request.Request(f"{url}/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            text = json.loads(r.read())["choices"][0]["message"]["content"].strip()
            return text.splitlines()[0].strip() if text else ""
    return stt


# Speech-to-text methods. "name:arg" passes arg (an adapter name or a server URL).
STT_METHODS = {
    "whisper-hint": lambda arg: whisper("en", True),          # the live server's method
    "whisper-plain": lambda arg: whisper("en", False),
    "whisper-hindi": lambda arg: whisper("hi", False),
    "whisper-translate": lambda arg: whisper("hi", False, task="translate"),    # Hindi/Hinglish speech -> English text
    "whisper-translate-hint": lambda arg: whisper("hi", True, task="translate"),
    "whisper-lora": lambda arg: whisper("en", False, arg),    # whisper-lora:<adapter name>
    "whisper-lora-hint": lambda arg: whisper("en", True, arg),
    "moonshine": lambda arg: moonshine(arg or "UsefulSensors/moonshine-base"),  # moonshine:<fine-tune or id>
    "moonshine-onnx": lambda arg: moonshine_onnx(arg, True),     # moonshine-onnx:<export name>, int8 (the Pi path)
    "moonshine-onnx-fp32": lambda arg: moonshine_onnx(arg, False),
    "llama-audio": lambda arg: llama_audio(arg),               # llama-audio:http://127.0.0.1:8803/v1
    "llama-audio-hint": lambda arg: llama_audio(arg, True),
}


def cache_name(method: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", method)


def transcripts(rec: str, method: str) -> list[str]:
    cache = SAMPLES / rec / f"heard-{cache_name(method)}.json"
    cases = load_cases(rec)
    if cache.exists():
        heard = json.loads(cache.read_text())
        if len(heard) == len(cases):
            return heard
    name, _, arg = method.partition(":")
    stt = STT_METHODS[name](arg)
    heard = [stt(case_audio(rec, c["segs"])) for c in cases]
    cache.write_text(json.dumps(heard, ensure_ascii=False, indent=1))
    return heard


def stt_score(rec: str, method: str) -> dict:
    """Word error rate of a speech-to-text method against the reference texts (case and punctuation ignored)."""
    import jiwer
    norm = lambda t: re.sub(r"[^a-z0-9 ]", " ", t.lower()).split()  # noqa: E731
    rows = []
    for c, heard in zip(load_cases(rec), transcripts(rec, method)):
        ref, hyp = " ".join(norm(c["said"])), " ".join(norm(heard))
        rows.append({"said": c["said"], "heard": heard, "wer": jiwer.wer(ref, hyp) if ref else 0.0, "exact": ref == hyp})
    total_words = sum(len(norm(c["said"])) for c in load_cases(rec))
    wer = sum(x["wer"] * len(norm(x["said"])) for x in rows) / max(1, total_words)
    return {"wer": wer, "exact": sum(x["exact"] for x in rows), "total": len(rows), "rows": rows}


def score(llm: str, rec: str = "rec1", method: str = "whisper-hint", no_rules: bool = True,
          no_examples: bool = True, compact: bool = False) -> dict:
    cfg = ls.load_personas()
    apps = list(ls.APP_NAMES.values())
    brain = ls.Brain(cfg, llm)
    brain.tools, brain.no_rules, brain.compact = HOUSE_TOOLS, no_rules, compact
    if no_examples:
        brain.examples = lambda pid: []
    rows, ok = [], 0
    for c, heard in zip(load_cases(rec), transcripts(rec, method)):
        pid, text = brain.pick_persona(heard)
        try:
            d = brain.decide(pid, text, apps, {"screen": c["screen"], "volume": 20})
        except Exception as e:  # noqa: BLE001
            d = {"action": f"error {e}"}
        good = (d["action"] in c["actions"]
                and (not c["app"] or d.get("app") == c["app"] or (c["app"] == "YouTube" and not d.get("app")))
                and (not c["query"] or c["query"] in (d.get("query") or "").lower()))
        ok += good
        rows.append({"said": c["said"], "heard": heard, "action": d["action"], "app": d.get("app"),
                     "query": d.get("query"), "pass": good})
    return {"ok": ok, "total": len(rows), "acc": ok / len(rows), "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="http://127.0.0.1:8802/v1")
    ap.add_argument("--rec", default="rec1")
    ap.add_argument("--stt", default="whisper-hint", help=f"one of {list(STT_METHODS)}, some take :arg")
    ap.add_argument("--stt-only", action="store_true", help="only transcribe and score the text (word error rate)")
    ap.add_argument("--rules", action="store_true", help="keep the rule shortcuts (base models)")
    ap.add_argument("--compact", action="store_true", help="compact prompt and answer (compact fine-tunes)")
    args = ap.parse_args()
    if args.stt_only:
        r = stt_score(args.rec, args.stt)
        for x in r["rows"]:
            print(f"wer {x['wer']:.2f} said={x['said']!r} heard={x['heard']!r}")
        print(f"{args.stt}: WER {r['wer']:.1%}, exact {r['exact']}/{r['total']}")
        return
    r = score(args.llm, args.rec, args.stt, no_rules=not args.rules, no_examples=not args.rules, compact=args.compact)
    for x in r["rows"]:
        print(f"{'PASS' if x['pass'] else 'FAIL'} said={x['said']!r} heard={x['heard']!r} -> {x['action']} "
              f"app={x['app']!r} q={x['query']!r}")
    print(f"voice score {r['ok']}/{r['total']} = {r['acc']:.1%}")


if __name__ == "__main__":
    main()
