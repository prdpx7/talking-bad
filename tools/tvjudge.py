"""Character score for a tvbench run: a large model rates each chat reply from 1 to 5.

5 = unmistakably this character, witty, and answers what the user said. 1 = generic, wrong or off-topic.
Rates the memory suite's chat-like turns (greet, chat, fact, suggest, joke). Writes the scores into the bench file.

Run: python3 tools/tvjudge.py data/bench/NAME.json [--llm http://127.0.0.1:8800]
"""

import argparse
import json
import statistics
import tomllib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KINDS = ("greet", "chat", "fact", "suggest", "joke")


def rate(llm: str, persona: str, rows: list[dict]) -> list[int]:
    items = "\n".join(f'{i + 1}. user: "{r["user"]}" / reply: "{r["reply"]}"' for i, r in enumerate(rows))
    prompt = f"""A TV voice assistant plays this character: {persona}
Rate each reply from 1 to 5.
5: unmistakably this character's voice, witty or sharp, and it answers what the user said.
3: fine but generic; could be any assistant.
1: wrong, off-topic, robotic, or breaks character.
Replies must be English and short; a reply that ignores the user's words is at most 2.

{items}

Answer with JSON: {{"scores": [n, ...]}} with exactly {len(rows)} numbers."""
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 400,
            "chat_template_kwargs": {"enable_thinking": False}, "response_format": {"type": "json_object"}}
    req = urllib.request.Request(llm + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        scores = json.loads(json.loads(r.read())["choices"][0]["message"]["content"])["scores"]
    return [int(s) for s in scores][:len(rows)] if len(scores) >= len(rows) else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("--llm", default="http://127.0.0.1:8800")
    a = ap.parse_args()
    path = Path(a.bench)
    data = json.loads(path.read_text())
    personas = tomllib.load(open(REPO / "data" / "personas.toml", "rb"))["persona"]
    rows = [r for r in data["results"].get("memory", []) if r["kind"] in KINDS and r["reply"]]
    groups = {}
    for r in rows:
        groups.setdefault((r["evening"], r["persona"]), []).append(r)

    def one(key):
        (_, pid), rs = key, groups[key]
        return rs, rate(a.llm, personas[pid]["prompt"], rs)

    with ThreadPoolExecutor(8) as pool:
        for rs, scores in pool.map(one, groups):
            for r, s in zip(rs, scores):
                r["character"] = s
    got = [r["character"] for r in rows if "character" in r]
    by = {}
    for r in rows:
        if "character" in r:
            by.setdefault(r["persona"], []).append(r["character"])
    data["summary"]["character"] = {"mean": round(statistics.mean(got), 2) if got else None, "n": len(got),
                                    "by_persona": {p: round(statistics.mean(v), 2) for p, v in by.items()}}
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    print(json.dumps(data["summary"]["character"], indent=1))


if __name__ == "__main__":
    main()
