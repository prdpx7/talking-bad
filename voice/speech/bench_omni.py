"""Word error rate of an audio-in LLM (LFM3-Omni through llama-server) on the held-out speech test sets.

The model hears each clip with an ASR system prompt. Compare with Moonshine's numbers from bench_real.py.

Run: python3 voice/speech/bench_omni.py --llm http://127.0.0.1:8810 [--sets real,hinglish] [--prompt "..."]
"""

import argparse
import base64
import json
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from bench_real import wer  # noqa: E402

PROMPTS = {
    "asr": "Perform ASR in English.",
    "hinglish": "Transcribe this voice command to a TV word for word. The speaker mixes English and Hindi. Write Hindi "
                "words in Roman letters as they sound (Hinglish); never translate.",
}


def transcribe(llm: str, wav: bytes, system: str) -> str:
    body = {"messages": [{"role": "system", "content": system},
                         {"role": "user", "content": [{"type": "input_audio", "input_audio": {
                             "data": base64.b64encode(wav).decode(), "format": "wav"}}]}],
            "temperature": 0, "max_tokens": 80}
    req = urllib.request.Request(llm + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="http://127.0.0.1:8810")
    ap.add_argument("--sets", default="real,hinglish")
    ap.add_argument("--prompt", default="hinglish", help="a key of PROMPTS or a literal system prompt")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    system = PROMPTS.get(a.prompt, a.prompt)
    rows = []
    for name in a.sets.split(","):
        errs = n = 0
        took = []
        for line in open(REPO / "data" / "testset" / f"{name}.jsonl"):
            g = json.loads(line)
            t = time.time()
            hyp = transcribe(a.llm, (REPO / g["clip"]).read_bytes(), system)
            took.append(time.time() - t)
            e, k = wer(g["text"], hyp)
            errs, n = errs + e, n + k
            rows.append({"set": name, "clip": g["clip"], "ref": g["text"], "hyp": hyp, "moonshine": g.get("moonshine")})
        took.sort()
        print(f"{name}: WER {100 * errs / max(1, n):.1f}% over {n} words, p50 {took[len(took) // 2]:.2f}s", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
