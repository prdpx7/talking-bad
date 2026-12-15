"""Finds failed voice turns without hand labels. Part of the nightly loop.

For every recorded turn (edge server TURN_LOG: turns.jsonl + clips):
  1. Whisper large-v3-turbo writes a reference transcript (cached).
  2. The deployed brain is replayed twice, in turn order with the real gaps: once on what the edge server heard,
     once on Whisper's text. Different decisions mean the speech model caused a wrong action.
  3. Implicit signals: the user repeats themself, or says no/stop/wrong, soon after a turn.

Writes DIR/whisper.json (cache), DIR/mined.jsonl (one row per turn) and DIR/report.md.

Run (GPU for Whisper; a local llama-server with the deployed brain gguf):
  cd voice/teacher && uv run ../../tools/mine_turns.py DIR --llm http://127.0.0.1:8383/v1
DIR holds turns.jsonl and the clip folders (rsync of the edge server's TURN_LOG).
"""
import argparse
import json
import re
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO / "server"), str(REPO / "voice" / "teacher")]

import brain  # noqa: E402

NEGATIVE = re.compile(r"^(no|nahi|nahin|stop|wrong|galat|not that|ruko|cancel|band karo)\b", re.I)
REPEAT_S = 20  # a similar command this soon after a turn means the turn failed


def words(t: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]", " ", t.lower().replace("-", " ")).split()


def wer(ref: str, hyp: str) -> float:
    r, h = words(ref), words(hyp)
    if not r:
        return 0.0 if not h else 1.0
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / len(r)


def key(d: dict) -> tuple:
    """The part of a decision that matters to the user: what happens on the TV."""
    q = re.sub(r"[^a-z0-9]", "", (d.get("query") or "").lower())
    return d.get("action"), d.get("app") or "", q, d.get("level") or 0


class Clock:
    """brain.time stand-in, so the replay forgets context after the same gaps the real turns had."""
    now = 0.0

    def time(self):
        return self.now

    def __getattr__(self, name):
        return getattr(time, name)


def transcribe(clips: list[Path], cache_path: Path) -> dict:
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = [c for c in clips if c.name not in cache and c.exists()]
    if todo:
        import soundfile as sf
        from common import Transcriber
        asr = Transcriber()
        for i, c in enumerate(todo):
            wav, sr = sf.read(c, dtype="float32")
            cache[c.name] = asr(wav, sr)
            if i % 50 == 0:
                print(f"  whisper {i}/{len(todo)}", flush=True)
                cache_path.write_text(json.dumps(cache, indent=0, ensure_ascii=False))
        cache_path.write_text(json.dumps(cache, indent=0, ensure_ascii=False))
    return cache


def replay(turns: list[dict], texts: list[str], llm: str, clock: Clock) -> list[tuple[str, dict]]:
    cfg = brain.load_personas()
    mind = brain.Brain(cfg, llm)
    mind.no_rules, mind.compact, mind.prefix_cache, mind.recap_turns = True, True, False, 3  # as edge_server
    mind.examples = lambda pid: []
    apps = list(brain.APP_NAMES.values())
    out = []
    for t, text in zip(turns, texts):
        clock.now = time.mktime(time.strptime(t["time"], "%Y-%m-%d %H:%M:%S"))
        pid, rest = mind.pick_persona(text)
        if brain.is_noise(text):
            out.append((pid, {"action": "chat", "app": "", "query": "", "level": 0}))
            continue
        try:
            d = mind.decide(pid, rest or text, apps, {"screen": t.get("screen") or "home screen", "volume": None})
        except Exception as e:  # noqa: BLE001
            d = {"action": "error", "say": str(e)}
        out.append((pid, d))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--llm", default="http://127.0.0.1:8383/v1")
    a = ap.parse_args()
    turns = [json.loads(x) for x in open(a.dir / "turns.jsonl") if x.strip()]
    turns = [t for t in turns if t.get("clip") and (a.dir / t["clip"]).exists()]
    # Clips replayed by test scripts come every 1-2 s; a person cannot speak that fast. Keep real use only.
    ts = [time.mktime(time.strptime(t["time"], "%Y-%m-%d %H:%M:%S")) for t in turns]
    turns = [t for i, t in enumerate(turns)
             if (i == 0 or ts[i] - ts[i - 1] >= 4) and (i + 1 == len(turns) or ts[i + 1] - ts[i] >= 4)]
    print(len(turns), "turns with clips", flush=True)
    ref = transcribe([a.dir / t["clip"] for t in turns], a.dir / "whisper.json")

    clock = Clock()
    brain.time = clock
    heard = [t["heard"] for t in turns]
    truth = [ref.get(Path(t["clip"]).name, "") for t in turns]
    got = replay(turns, heard, a.llm, clock)
    want = replay(turns, truth, a.llm, clock)

    rows = []
    for i, t in enumerate(turns):
        nxt = turns[i + 1] if i + 1 < len(turns) else None
        gap = (time.mktime(time.strptime(nxt["time"], "%Y-%m-%d %H:%M:%S"))
               - time.mktime(time.strptime(t["time"], "%Y-%m-%d %H:%M:%S"))) if nxt else 1e9
        nxt_ref = ref.get(Path(nxt["clip"]).name, "") if nxt else ""
        repeated = gap < REPEAT_S and SequenceMatcher(None, words(truth[i]).__str__(), words(nxt_ref).__str__()).ratio() > 0.6
        negated = gap < REPEAT_S and bool(NEGATIVE.search(nxt_ref.strip()))
        (p_got, d_got), (p_want, d_want) = got[i], want[i]
        flags = []
        if wer(truth[i], heard[i]) > 0.25:
            flags.append("stt")
        if p_got != p_want:
            flags.append("persona")
        if key(d_got) != key(d_want):
            flags.append("action")
        if repeated:
            flags.append("repeated")
        if negated:
            flags.append("negated")
        rows.append({"time": t["time"], "clip": t["clip"], "heard": heard[i], "whisper": truth[i],
                     "wer": round(wer(truth[i], heard[i]), 3), "persona": [p_got, p_want],
                     "decision": {k: d_got.get(k) for k in ("action", "app", "query", "level")},
                     "decision_whisper": {k: d_want.get(k) for k in ("action", "app", "query", "level")},
                     "logged": t.get("decision", {}).get("action"), "flags": flags})
    with open(a.dir / "mined.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(rows)
    tot_w = sum(len(words(r["whisper"])) for r in rows) or 1
    corpus_wer = sum(wer(r["whisper"], r["heard"]) * len(words(r["whisper"])) for r in rows) / tot_w
    count = lambda f: sum(f in r["flags"] for r in rows)  # noqa: E731
    lines = [f"# Mined turns ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"- turns: {n}",
             f"- speech-to-text WER vs Whisper: {corpus_wer:.1%}; turns with WER > 25%: {count('stt')}",
             f"- wrong character because of speech-to-text: {count('persona')}",
             f"- different TV action because of speech-to-text: {count('action')}",
             f"- repeated by the user within {REPEAT_S}s: {count('repeated')}; followed by no/stop: {count('negated')}",
             f"- any flag: {sum(bool(r['flags']) for r in rows)}", "", "## Flagged turns", "",
             "| time | heard | Whisper | flags | action (heard -> Whisper) |", "|---|---|---|---|---|"]
    for r in rows:
        if r["flags"]:
            dg, dw = r["decision"], r["decision_whisper"]
            act = lambda d: f"{d['action']} {d.get('app') or ''} {d.get('query') or ''}".strip()  # noqa: E731
            lines.append(f"| {r['time'][5:]} | {r['heard']} | {r['whisper']} | {' '.join(r['flags'])} | "
                         f"{act(dg)} -> {act(dw)} |")
    (a.dir / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:9]))


if __name__ == "__main__":
    main()
