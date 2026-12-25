"""Nightly speech-to-text loop: real TV turns -> teacher labels -> fine-tune -> gate -> deploy.

1. Sync the edge server's turn log from the Pi (rsync) into data/turns.
2. Keep real use (turns at least 4 s apart; test replays come every 1-2 s) and leave out test-set clips.
3. Teacher label: Whisper large-v3-turbo with the persona and app names as prompt (7.6% WER on the real test set).
   The user's own transcripts in data/speech/human-labels.jsonl replace Whisper's.
   Skip empty, non-Latin, noise and long labels. Cached in data/turns/teacher.json.
4. New labelled turns go into data/speech/manifest.jsonl (source household-turn, weighted like household
   clips) with 2 augmented copies each.
5. With at least --min-new new turns: fine-tune the live model 2 epochs on the whole manifest.
6. Gate on fixed held-out sets: data/testset/real.jsonl (real turns only) and data/testset/hinglish.jsonl.
   Ship only if real WER and persona are no worse, real WER is lower or exact is higher, and Hinglish WER is
   at most 1 point worse.
7. Deploy: ONNX export, copy to the Pi as models/<name>, point models/moon-live at it, restart talking-bad-edge after
   10 quiet minutes. data/speech/LIVE.txt names the live model; the previous one stays on the Pi.
Report: data/loop/<date>.md.

Run: cd train && uv run --with onnxscript --with onnx --with onnxruntime stt/loop_stt.py
     [--min-new 20] [--no-deploy]
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "speech"
TURNS = REPO / "data" / "turns"
PI = os.environ.get("PI_HOST", "user@<pi-address>")      # ssh target of the Pi (loop/nightly.sh reads data/local.env)
PI_DIR = os.environ.get("PI_DIR", "homelab/talking-bad")  # the stack folder on the Pi, relative to its home directory
sys.path[:0] = [str(Path(__file__).parent), str(REPO / "server")]
from bench_real import Model, words, wer  # noqa: E402
from make_corpus import augment  # noqa: E402

# Teacher prompt: persona call names, app names, common Hindi verbs (data/personas.toml speech_prompt).
PROMPT = tomllib.load(open(REPO / "data" / "personas.toml", "rb")).get("speech_prompt", "")


def log(msg: str, report: list):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    report.append(f"- {line}")


def real_turns() -> list[dict]:
    turns = [json.loads(x) for x in open(TURNS / "turns.jsonl") if x.strip()]
    turns = [t for t in turns if t.get("clip") and (TURNS / t["clip"]).exists()]
    ts = [time.mktime(time.strptime(t["time"], "%Y-%m-%d %H:%M:%S")) for t in turns]
    return [t for i, t in enumerate(turns)
            if (i == 0 or ts[i] - ts[i - 1] >= 4) and (i + 1 == len(turns) or ts[i + 1] - ts[i] >= 4)]


def score(model_dir: str, set_name: str, only_real_turns: bool = False) -> dict:
    import brain
    import tomllib
    rows = [json.loads(x) for x in open(REPO / "data" / "testset" / f"{set_name}.jsonl")]
    if only_real_turns:
        rows = [r for r in rows if r.get("source") == "real-turn"]
    mind = brain.Brain(tomllib.load(open(REPO / "data" / "personas.toml", "rb")), "http://unused")
    m = Model(model_dir)
    e = n = ex = pok = pn = 0
    for r in rows:
        w, _ = sf.read(REPO / r["clip"], dtype="float32")
        h = m(w if w.ndim == 1 else w.mean(1))
        a, b = wer(r["text"], h)
        e, n, ex = e + a, n + b, ex + (a == 0)
        if "persona" in r:
            mind.last = None  # each clip on its own: a sticky persona from the clip before cost ~12 of 70 (20 Dec)
            want = mind.default if r["persona"] == "default" else r["persona"]
            pok, pn = pok + (mind.pick_persona(h)[0] == want), pn + 1
    del m
    import torch
    torch.cuda.empty_cache()
    return {"wer": round(e / max(n, 1), 4), "exact": ex, "persona": pok, "n": len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-new", type=int, default=20)
    ap.add_argument("--no-deploy", action="store_true")
    a = ap.parse_args()
    report = [f"# Speech loop {time.strftime('%Y-%m-%d %H:%M')}", ""]
    out = REPO / "data" / "loop"
    out.mkdir(parents=True, exist_ok=True)
    rpath = out / f"{time.strftime('%Y-%m-%d')}.md"
    try:
        run(a, report)
    except Exception as e:  # noqa: BLE001
        log(f"FAILED: {e!r}", report)
        raise
    finally:
        rpath.write_text("\n".join(report) + "\n")


def run(a, report):
    # 1-2. sync and select
    subprocess.run(["rsync", "-a", "--exclude", "collect", f"{PI}:{PI_DIR}/turns/", f"{TURNS}/"], check=True)
    # every held-out set: real (gate), hinglish (gate) and live (tvbench); live leaked into training on 20 Dec
    test = {json.loads(x)["clip"] for n in ("real", "hinglish", "live") for x in open(REPO / "data" / "testset" / f"{n}.jsonl")}
    turns = [t for t in real_turns() if f"data/turns/{t['clip']}" not in test
             and f"data/turns/old/{Path(t['clip']).name}" not in test]
    seen = {json.loads(x).get("turn") for x in open(DATA / "manifest.jsonl")} - {None}
    new = [t for t in turns if t["clip"] not in seen]
    log(f"{len(turns)} real turns outside the test set, {len(new)} not yet in training", report)
    if len(new) < a.min_new:
        log(f"fewer than {a.min_new} new turns: nothing to train", report)
        return

    # 3. teacher labels
    cache_path = TURNS / "teacher.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = [t for t in new if t["clip"] not in cache]
    if todo:
        teacher = Model("openai/whisper-large-v3-turbo", PROMPT)
        for t in todo:
            w, _ = sf.read(TURNS / t["clip"], dtype="float32")
            cache[t["clip"]] = teacher(w if w.ndim == 1 else w.mean(1))
        cache_path.write_text(json.dumps(cache, indent=0, ensure_ascii=False))
        del teacher
    human = DATA / "human-labels.jsonl"  # the user's own transcripts beat Whisper's
    for x in (open(human) if human.exists() else []):
        r = json.loads(x)
        cache[r["clip"]] = r["text"]
    # 4. into the manifest
    rng = random.Random(len(seen))
    added = 0
    with open(DATA / "manifest.jsonl", "a") as man:
        for t in new:
            text = cache.get(t["clip"], "").strip()
            ok = (text and text.isascii() and 1 <= len(words(text)) <= 16 and not re.search(r"[\[\(*♪]", text)
                  and not re.fullmatch(r"(?i)(thank you|you|bye|\.+)[.!]?", text))
            if not ok:
                continue
            w, sr = sf.read(TURNS / t["clip"], dtype="float32")
            base = f"turn-{Path(t['clip']).stem}"
            for k, x in enumerate([w] + [augment(w, rng) for _ in range(2)]):
                name = f"corpus/{base}-{k}.wav"
                sf.write(DATA / name, np.asarray(x, dtype=np.float32), sr)
                man.write(json.dumps({"audio": name, "text": text, "source": "household-turn", "turn": t["clip"]},
                                     ensure_ascii=False) + "\n")
            added += 1
    log(f"teacher-labelled and added {added} turns ({len(new) - added} skipped: empty, noise or non-Latin)", report)
    if added < a.min_new:
        log("too few usable turns: no training", report)
        return

    # 5. fine-tune
    live = (DATA / "LIVE.txt").read_text().strip()
    cand = f"moon-{time.strftime('%Y%m%d')}"
    subprocess.run([sys.executable, str(Path(__file__).parent / "train_moonshine.py"), "--model", str(DATA / "models" / live),
                    "--out", cand, "--epochs", "2", "--lr", "2e-5"], check=True,
                   stdout=open(REPO / "data" / "logs" / f"train-{cand}.log", "w"), stderr=subprocess.STDOUT)

    # 6. gate
    res = {}
    for m in (live, cand):
        res[m] = {"real": score(str(DATA / "models" / m), "real", only_real_turns=True),
                  "hinglish": score(str(DATA / "models" / m), "hinglish")}
        log(f"{m}: real {res[m]['real']}  hinglish {res[m]['hinglish']}", report)
    L, C = res[live], res[cand]
    better = (C["real"]["wer"] <= L["real"]["wer"] and C["real"]["persona"] >= L["real"]["persona"]
              and (C["real"]["wer"] < L["real"]["wer"] or C["real"]["exact"] > L["real"]["exact"])
              and C["hinglish"]["wer"] <= L["hinglish"]["wer"] + 0.01)
    (DATA / "loop-results.jsonl").open("a").write(json.dumps({"time": time.strftime("%F %T"), "live": live,
                                                              "cand": cand, **{k: v for k, v in res.items()},
                                                              "ship": better}) + "\n")
    if not better:
        log(f"{cand} is not better: {live} stays live", report)
        return
    if a.no_deploy:
        log(f"{cand} is better; --no-deploy given", report)
        return

    # 7. deploy
    subprocess.run([sys.executable, str(Path(__file__).parent / "export_moonshine.py"), "--model", cand], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["scp", "-rq", str(DATA / "onnx" / cand), f"{PI}:{PI_DIR}/models/"], check=True)
    quiet = (f"f={PI_DIR}/turns/turns.jsonl; while [ $(( $(date +%s) - $(stat -c %Y $f) )) -lt 600 ]; do sleep 60; done; "
             f"ln -sfn {cand} {PI_DIR}/models/moon-live && systemctl --user restart talking-bad-edge && sleep 8 && "
             f"systemctl --user is-active talking-bad-edge")
    r = subprocess.run(["ssh", PI, quiet], capture_output=True, text=True)
    if r.stdout.strip() != "active":
        subprocess.run(["ssh", PI, f"ln -sfn {live} {PI_DIR}/models/moon-live && systemctl --user restart talking-bad-edge"])
        log(f"talking-bad-edge did not come up with {cand}: rolled back to {live}", report)
        return
    (DATA / "LIVE.txt").write_text(cand + "\n")
    log(f"DEPLOYED {cand} (was {live})", report)


if __name__ == "__main__":
    main()
