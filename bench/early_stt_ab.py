"""A/B timing of early speech-to-text on a test edge server (TEST_HOOKS=1).

Each clip is uploaded twice in real time (20 ms chunks, as the TV does), once with early speech-to-text off
and once on (X-Early-STT), in random order. The server answers right after speech-to-text (X-STT-Only), so
the brain and the voices are not timed. Measured by the client: end of upload to the reply.

usage: early_stt_ab.py --edge http://<pi>:8766 --clips list.txt [--quiet 0.3] --out result.json
       list.txt: one clip path per line, relative to data/turns.
"""
import argparse
import json
import random
import sys
import time
import urllib.request
import wave
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PAD = 0.8  # --pad: seconds of silence after the early clip


def pcm(path: Path) -> bytes:
    with wave.open(str(path)) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, path
        return w.readframes(w.getnframes())


def upload(edge: str, body: bytes, quiet: float) -> dict:
    end: list = []

    def paced():
        start = time.time()
        for i in range(0, len(body), 640):
            wait = start + i / 32000 - time.time()
            if wait > 0:
                time.sleep(wait)
            yield body[i:i + 640]
        end.append(time.time())

    req = urllib.request.Request(edge + "/v2/voice", data=paced(), headers={
        "Content-Type": "application/octet-stream", "X-STT-Only": "1", "X-Early-STT": str(quiet), "X-Early-Pad": str(PAD)})
    with urllib.request.urlopen(req, timeout=60) as r:
        out = json.loads(r.read())
    out["client_s"] = round(time.time() - end[0], 3)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--edge", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--quiet", type=float, default=0.3)
    ap.add_argument("--pad", type=float, default=0.8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    global PAD
    PAD = a.pad
    if a.edge.rstrip("/").endswith(":8765"):
        sys.exit("refusing the live server")
    random.seed(7)
    res = []
    for clip in Path(a.clips).read_text().split():
        body = pcm(REPO / "data" / "turns" / clip)
        row = {"clip": clip, "dur": round(len(body) / 32000, 2)}
        for q in random.sample([0.0, a.quiet], 2):
            row["on" if q else "off"] = upload(a.edge.rstrip("/"), body, q)
        res.append(row)
        print(f"{clip} off {row['off']['client_s']:.3f} on {row['on']['client_s']:.3f} ({row['on']['early_stt']})"
              f"{'' if row['off']['heard'] == row['on']['heard'] else ' DIFF'} {row['off']['heard']!r}", flush=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
