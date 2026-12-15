"""Pre-renders every fixed spoken line in each persona's cloned voice (Chatterbox, GPU) for CPU servers.

The Pi cannot run Chatterbox, but most replies are prepared lines ("Opening Netflix, man."), so it plays
these files and uses a small voice only for free text. Lines with {app} are rendered for every app name,
{level} for 0-100 in steps of 5; lines with {query} are skipped (the Pi uses `search_cached` lines).

Run: cd voice/teacher && uv run render_lines.py [--verify]
--verify: transcribe every cached line with Whisper; a line whose words do not match (Chatterbox sometimes
garbles one) is rendered again, up to 5 tries, keeping the best take. Results cache in verify.json.
Output: data/voice-cache/<persona>/<sha1 of text>.wav and index.json ({persona: {text: file}}).
"""

import argparse
import hashlib
import json
import sys
import tempfile
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
import live_server as ls  # noqa: E402
from brain import APP_NAMES, load_personas  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "piper"))
from clean_set import cer  # noqa: E402

OUT = ls.REPO / "data" / "voice-cache"
# Lines the edge server says itself (edge_server.py).
SERVER_LINES = ["Heard you, but I can't do that one yet.", "Which one?", "What should I search?",
                "Something broke on my side. Try again."]


def texts(p: dict) -> list[str]:
    out = []
    for kind, lines in p.get("lines", {}).items():
        for line in lines:
            if "{query}" in line:
                continue
            if "{app}" in line:
                out += [line.format(app=a, level=0) for a in sorted(set(APP_NAMES.values()))]
            elif "{level}" in line:
                out += [line.format(level=n, app="") for n in range(0, 101, 5)]
            else:
                out.append(line)
    return out + p.get("search_cached", []) + SERVER_LINES


def chat_lines(pid: str) -> list[str]:
    """The brain's trained chat replies (data/brain/handmade.toml): it says them word for word, so they can be
    cached too. {title} is filled with each comedy pick from vocab.toml."""
    brain_dir = ls.REPO / "data" / "brain"
    if not (brain_dir / "handmade.toml").exists():
        return []
    lines = tomllib.load(open(brain_dir / "handmade.toml", "rb")).get(pid, {})
    picks = tomllib.load(open(brain_dir / "vocab.toml", "rb")).get("comedy_picks", [])
    out = []
    for group in lines.values():
        for line in group:
            out += [line.format(title=t) for t in picks] if "{title}" in line else [line]
    return out


def verify(voices, index: dict, max_cer: float = 0.1, tries: int = 5):
    import torch
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", "openai/whisper-large-v3-turbo", device=0, dtype=torch.float16)
    heard = lambda wav: asr(str(wav), generate_kwargs={"language": "en"})["text"]
    vpath = OUT / "verify.json"
    checked = json.loads(vpath.read_text()) if vpath.exists() else {}
    for pid, lines in index.items():
        for t, name in lines.items():
            key = f"{pid}/{name}"
            if key in checked:
                continue
            f = OUT / pid / name
            score = cer(t, heard(f))
            for _ in range(tries if score > max_cer else 0):
                with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
                    tmp.write(voices.speak(pid, t))
                    tmp.flush()
                    s2 = cer(t, heard(tmp.name))
                    if s2 < score:
                        score = s2
                        f.write_bytes(Path(tmp.name).read_bytes())
                if score <= max_cer:
                    break
            checked[key] = round(score, 3)
            vpath.write_text(json.dumps(checked, indent=0))
        bad = [k for k, v in checked.items() if k.startswith(pid + "/") and v > max_cer]
        print(pid, "checked", len(lines), "| still off:", len(bad), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    cfg = load_personas()
    voices = ls.Voices(cfg["persona"])
    index_path = OUT / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    for pid, p in cfg["persona"].items():
        (OUT / pid).mkdir(parents=True, exist_ok=True)
        done = index.setdefault(pid, {})
        todo = [t for t in dict.fromkeys(texts(p) + chat_lines(pid)) if t not in done]
        print(pid, len(todo), "lines to render", flush=True)
        for i, t in enumerate(todo):
            name = hashlib.sha1(t.encode()).hexdigest()[:16] + ".wav"
            (OUT / pid / name).write_bytes(voices.speak(pid, t))
            done[t] = name
            if i % 20 == 0:
                index_path.write_text(json.dumps(index, indent=1, ensure_ascii=False))
                print(f"  {i}/{len(todo)} {t}", flush=True)
        index_path.write_text(json.dumps(index, indent=1, ensure_ascii=False))
    if args.verify:
        verify(voices, index)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
