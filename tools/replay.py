"""Replay real sessions from the turn log through a test edge server, and compare its actions with the live log.

Each session's recordings are sent in order to POST /v2/voice, so the server's conversation state (chat history,
the one-model brain's cached slot) builds up as it did that evening. /test/reset runs before every session.
Nothing reaches the TV: /v2/voice only returns the planned actions; the TV app is what carries them out.

The turn log keeps only the foreground app, so X-TV-State is rebuilt from it (no volume or media state).

Never point it at the live server (port 8765): it would add turns to the real log.

Run: python3 tools/replay.py --edge http://SERVER_IP:8766 --name base [--around 2026-12-19_220810-e158b3]
     [--recent 6] [--min-turns 4]
Output: data/bench/replay-<name>.md (one diff table per session) and data/bench/replay-<name>.json.
"""

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
import wave
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "server"))
import brain  # noqa: E402

TURNS = REPO / "data" / "turns"
GAP_S = 600  # a quiet gap this long starts a new session (the telemetry page groups by 20 minutes)
PACKAGES = {name: pkg for pkg, name in brain.APP_NAMES.items()}


def clip_path(clip: str) -> Path:
    return TURNS / (clip if "/" in clip else f"old/{clip}")


def ref(r: dict) -> str:
    c = r.get("clip") or ""
    return c[:-4].replace("/", "_", 1) if c.endswith(".wav") else r.get("time", "").replace(" ", "_")


def sessions(rows: list[dict]) -> list[list[dict]]:
    out: list[list[dict]] = []
    last = None
    for r in rows:
        t = time.mktime(time.strptime(r["time"], "%Y-%m-%d %H:%M:%S"))
        if last is None or t - last > GAP_S:
            out.append([])
        out[-1].append(r)
        last = t
    return out


def pcm(path: Path) -> bytes:
    with wave.open(str(path)) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, path
        return w.readframes(w.getnframes())


PACE = False  # --pace: send the audio in 20 ms chunks at the speed it was spoken, as the TV app does


def paced(body: bytes, end: list):
    """The upload as the TV sends it: 20 ms chunks in real time; end[0] = when the last chunk went out."""
    start = time.time()
    for i in range(0, len(body), 640):
        wait = start + i / 32000 - time.time()
        if wait > 0:
            time.sleep(wait)
        yield body[i:i + 640]
    end.append(time.time())


def post(url: str, body: bytes, headers: dict, timeout: float = 120) -> tuple[list[dict], float]:
    """The reply's JSON lines and the seconds from the end of the upload to the first line."""
    end: list = []
    req = urllib.request.Request(url, data=paced(body, end) if PACE else body, headers=headers)
    t0 = time.time()
    lines, first = [], None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            if raw.strip():
                first = first if first is not None else time.time() - (end[0] if end else t0)
                lines.append(json.loads(raw))
    return lines, first or 0.0


def replay_turn(edge: str, r: dict) -> dict:
    screen = r.get("screen") or ""
    state = {"foreground": PACKAGES.get(screen, screen)}
    headers = {"Content-Type": "application/octet-stream", "X-Stream": "1",  # streamed reply, as the TV app asks
               "X-TV-State": urllib.parse.quote(json.dumps(state))}
    lines, first = post(edge + "/v2/voice", pcm(clip_path(r["clip"])), headers)
    head = lines[0] if lines else {}
    say = " ".join(x.get("voice", {}).get("text", "") for x in lines).strip()
    return {"heard": head.get("heard", ""), "persona": head.get("persona", ""), "actions": head.get("actions", []),
            "decision": head.get("decision", {}), "say": say, "first_s": round(first, 2),
            "timing": head.get("timing", {})}


def describe(action: str, query: str, say: str) -> str:
    a = action or "-"
    if query:
        a += f' "{query}"'
    return f"{a} · {say}" if say else a


def cell(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--edge", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--around", action="append", default=[], help="a turn reference; its whole session is replayed")
    ap.add_argument("--recent", type=int, default=6, help="also replay this many of the latest sessions")
    ap.add_argument("--min-turns", type=int, default=4, help="skip shorter sessions in --recent")
    ap.add_argument("--pace", action="store_true", help="upload in real time (20 ms chunks), as the TV does")
    a = ap.parse_args()
    global PACE
    PACE = a.pace
    if a.edge.rstrip("/").endswith(":8765"):
        sys.exit("refusing to replay into the live server")
    edge = a.edge.rstrip("/")

    rows = [json.loads(x) for x in (TURNS / "turns.jsonl").read_text().splitlines() if x.strip()]
    rows = [r for r in rows if r.get("clip") and clip_path(r["clip"]).exists()]
    ss = sessions(rows)
    picked = [s for s in ss if any(ref(r) in a.around for r in s)]
    picked += [s for s in ss[::-1] if len(s) >= a.min_turns and s not in picked][:a.recent]
    picked.sort(key=lambda s: s[0]["time"])

    out, md = [], [f"# Replay: {a.name}", "",
                   f"Edge {edge}. {sum(map(len, picked))} turns in {len(picked)} sessions, replayed from the recordings.",
                   "Old = live turn log. New = this server. First audio is measured by the replay client.", ""]
    changed = 0
    for s in picked:
        urllib.request.urlopen(urllib.request.Request(edge + "/test/reset", data=b"x"), timeout=30).read()
        md += [f"## Session {s[0]['time']} – {s[-1]['time'][11:]} ({len(s)} turns)", "",
               "| Turn | Heard (STT) | Old Action & Reply (Live Log) | New Action & Reply (Candidate) "
               "| New TV Actions JSON | First Audio (s) |", "|---|---|---|---|---|---|"]
        for r in s:
            try:
                n = replay_turn(edge, r)
            except Exception as e:  # noqa: BLE001
                n = {"heard": "", "persona": "", "actions": [], "decision": {}, "say": f"(error: {e})", "first_s": 0}
            d = r.get("decision") or {}
            nd = n["decision"]
            old = describe(d.get("action", ""), d.get("query", ""), d.get("say", ""))
            new = describe(nd.get("action", ""), nd.get("query", ""), n["say"])
            diff = (d.get("action"), d.get("query", "")) != (nd.get("action"), nd.get("query", ""))
            changed += diff
            heard = r.get("heard", "") + ("" if n["heard"] == r.get("heard", "") else f" (now: {n['heard']})")
            md.append(f"| {'**' if diff else ''}{r['time'][11:]}{'**' if diff else ''} `{ref(r)}` | {cell(heard)} "
                      f"| {cell(old)} | {cell(new)} | `{cell(json.dumps(n['actions'], ensure_ascii=False))}` "
                      f"| {n['first_s']:.2f} |")
            out.append({"ref": ref(r), "time": r["time"], "old": {"heard": r.get("heard", ""), "decision": d,
                        "actions": r.get("actions", []), "first_audio_s": r.get("first_audio_s")}, "new": n})
            print(f"{r['time']} {'*' if diff else ' '} {r.get('heard', '')[:50]!r} -> {new[:70]}", flush=True)
        md.append("")
    md.insert(4, f"Turns whose action or query changed: {changed} of {len(out)} (rows in bold).\n")
    bench = REPO / "data" / "bench"
    (bench / f"replay-{a.name}.md").write_text("\n".join(md) + "\n")
    (bench / f"replay-{a.name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"changed {changed}/{len(out)}; wrote data/bench/replay-{a.name}.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
