"""Speaks free text in a persona's cloned voice (Chatterbox on the GPU) for the Pi's edge server.

The Pi plays pre-rendered lines for fixed replies; free text (chat, web answers) comes here when the PC
is on, so the voice never switches to a generic one mid-conversation. The edge server falls back to Piper
when this server does not answer in time.

  POST /tts  JSON {"persona": "NAME", "text": "..."} -> audio/wav
  GET  /health

Run: cd voice/teacher && uv run tts_server.py --port 8770
"""

import argparse
import json
import logging
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
import live_server as ls  # noqa: E402
from brain import load_personas  # noqa: E402

log = logging.getLogger("tts")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8770)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    voices = ls.Voices(load_personas()["persona"])

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            self._send(200 if self.path == "/health" else 404, b"ok", "text/plain")

        def do_POST(self):
            if self.path != "/tts":
                return self._send(404, b"not found", "text/plain")
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                pid, text = req["persona"], req["text"].strip()[:300]
                if pid not in voices.conds or not text:
                    return self._send(400, b"bad persona or text", "text/plain")
                t = time.time()
                wav = voices.speak(pid, text)
                log.info("%s %.2fs %r", pid, time.time() - t, text)
                self._send(200, wav, "audio/wav")
            except Exception as e:  # noqa: BLE001
                log.exception("tts failed")
                self._send(500, str(e).encode(), "text/plain")

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    log.info("tts on :%d", args.port)
    ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
