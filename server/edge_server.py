"""Voice server for CPU devices (Pi 5, phone-class boards): the GPU server's behavior with small models.

  POST /v2/voice  body: 16 kHz mono 16-bit PCM; header X-TV-State: URL-encoded JSON from the TV app
                  (installed apps, foreground package, volume). reply: JSON {heard, persona, voice, actions};
                  the TV app executes the actions (docs/specs/app-actions.md). No adb from the server.
  POST /voice     old API: WAV reply with X-Transcript / X-Reply headers, actions run over adb.
  GET  /health

Steps: whisper.cpp server (speech-to-text, with a vocabulary prompt) -> brain.py (clean-up, persona,
fine-tuned LLM on llama-server, slot checks) -> web search or an adb action on the TV -> Piper voice.
The TV's address is the address the request came from.

Environment:
  WHISPER_URL  whisper.cpp server, default http://127.0.0.1:8181
  LLM_URL      llama-server with the fine-tuned brain, default http://127.0.0.1:8282/v1
  VOICE        Piper voice .onnx (default voice); a persona may set `piper = "path.onnx"` in the config
  TV_CONFIG    personas.toml (personas, tools, search_url)
  PORT         default 8765
"""

import io
import json
import logging
import os
import time
import urllib.parse
import urllib.request
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import brain

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("edge")

WHISPER_URL = os.environ.get("WHISPER_URL", "http://127.0.0.1:8181")
LLM_URL = os.environ.get("LLM_URL", "http://127.0.0.1:8282/v1")
VOICE = os.environ.get("VOICE", "/models/piper/en_US-lessac-medium.onnx")


def read_chunked(rfile) -> bytes:
    """Chunked request body (the TV streams while the user speaks); a hang-up returns what arrived."""
    body = bytearray()
    while True:
        line = rfile.readline()
        if not line:
            return bytes(body)
        size = int(line.split(b";")[0].strip(), 16)
        if size == 0:
            rfile.readline()
            return bytes(body)
        body += rfile.read(size)
        rfile.readline()


def pcm_to_wav(pcm: bytes, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)
    return buf.getvalue()


class Whisper:
    """whisper.cpp's server: multipart POST /inference."""

    def __init__(self, url: str, prompt: str):
        self.url, self.prompt = url.rstrip("/"), prompt

    def __call__(self, pcm: bytes) -> str:
        boundary = uuid.uuid4().hex
        fields = {"response_format": "json", "temperature": "0", "language": "en", "prompt": self.prompt}
        body = b""
        for k, v in fields.items():
            body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
        body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
                 "Content-Type: audio/wav\r\n\r\n").encode() + pcm_to_wav(pcm) + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(f"{self.url}/inference", data=body,
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(req, timeout=30) as r:
            text = json.loads(r.read()).get("text", "").strip()
        return text[len(self.prompt):].strip() if text.startswith(self.prompt) else text


class Voices:
    """Piper voices: one per persona if configured, else the default voice."""

    def __init__(self, personas: dict):
        from piper_tts import PiperVoice
        self._load = PiperVoice.load
        self.cache = {}
        self.paths = {pid: p.get("piper", VOICE) for pid, p in personas.items()}

    def __call__(self, pid: str, text: str) -> bytes:
        path = self.paths.get(pid, VOICE)
        if path not in self.cache:
            self.cache[path] = self._load(path)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            self.cache[path].synthesize_wav(text, w)
        return buf.getvalue()


def main():
    cfg = brain.load_personas()
    names = sorted({n for p in cfg["persona"].values() for n in p["names"][:2]})
    hint = (", ".join(names) + ". " + ", ".join(brain.APP_NAMES.values()) + ". volume kam kar, awaaz badhao, "
            "khol, kholo, laga, chala, click kar, neeche, upar, aage, peeche, ruko, band kar, dhundo, search kar.")
    stt = Whisper(WHISPER_URL, hint)
    mind = brain.Brain(cfg, LLM_URL)
    mind.no_rules = True                 # the fine-tuned brain does better without the rule shortcuts
    mind.examples = lambda pid: []       # fine-tuned: no few-shot turns, short prompt
    voices = Voices(cfg["persona"])
    tvstate = brain.TvState()
    pool = ThreadPoolExecutor(4)
    search_url = cfg.get("search_url", "")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, b"ok", "text/plain")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path == "/v2/voice":
                return self.voice_v2()
            if self.path != "/voice":
                return self._send(404, b"not found", "text/plain")
            t0 = time.time()
            if "chunked" in self.headers.get("Transfer-Encoding", ""):
                pcm = read_chunked(self.rfile)
            else:
                pcm = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if not pcm:
                return self._send(400, b"no audio", "text/plain")
            host = self.client_address[0]
            t1 = time.time()
            state_f, apps_f = pool.submit(brain.TvState.now, host), pool.submit(tvstate.installed, host)
            heard = stt(pcm)
            t2 = time.time()
            state, apps = state_f.result(), apps_f.result()
            pid, text = mind.pick_persona(heard)
            persona = mind.personas[pid]
            if brain.is_noise(heard):
                d = {"action": "chat", "app": "", "level": 0, "query": "", "say": persona["lines"]["none"][0]}
            else:
                try:
                    d = mind.decide(pid, text or heard, list(apps), state)
                except Exception:  # noqa: BLE001
                    log.exception("brain failed")
                    d = {"action": "chat", "app": "", "level": 0, "query": "", "say": persona["lines"]["unknown"][0]}
            if d["action"] == "web_search" and search_url:
                try:
                    d["say"] = mind.answer(pid, text, brain.web_search(search_url, d.get("query") or text)) or d["say"]
                except Exception:  # noqa: BLE001
                    log.exception("web search failed")
            t3 = time.time()
            pool.submit(brain.act, host, d, apps, state)
            wav = voices(pid, d["say"])
            t4 = time.time()
            log.info(json.dumps({"upload_s": round(t1 - t0, 2), "stt_s": round(t2 - t1, 2), "brain_s": round(t3 - t2, 2),
                                 "tts_s": round(t4 - t3, 2), "heard": heard, "persona": pid, **d, "tv": host},
                                ensure_ascii=False))
            self._send(200, wav, "audio/wav", {"X-Transcript": urllib.parse.quote(heard),
                                               "X-Reply": urllib.parse.quote(d["say"])})

        def voice_v2(self):
            t0 = time.time()
            if "chunked" in self.headers.get("Transfer-Encoding", ""):
                pcm = read_chunked(self.rfile)
            else:
                pcm = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if not pcm:
                return self._send(400, b"no audio", "text/plain")
            try:
                tv_state = json.loads(urllib.parse.unquote(self.headers.get("X-TV-State", "")) or "{}")
            except ValueError:
                tv_state = {}
            apps = brain.apps_from_state(tv_state) or {n: p for p, n in brain.APP_NAMES.items()}
            fg = tv_state.get("foreground", "")
            state = {"screen": brain.APP_NAMES.get(fg) or (fg or "home screen"), "volume": tv_state.get("volume")}
            t1 = time.time()
            heard = stt(pcm)
            t2 = time.time()
            pid, text = mind.pick_persona(heard)
            persona = mind.personas[pid]
            if brain.is_noise(heard):
                d = {"action": "chat", "app": "", "level": 0, "query": "", "say": persona["lines"]["none"][0]}
            else:
                try:
                    d = mind.decide(pid, text or heard, list(apps), state)
                except Exception:  # noqa: BLE001
                    log.exception("brain failed")
                    d = {"action": "chat", "app": "", "level": 0, "query": "", "say": persona["lines"]["unknown"][0]}
            if d["action"] == "web_search" and search_url:
                try:
                    d["say"] = mind.answer(pid, text, brain.web_search(search_url, d.get("query") or text)) or d["say"]
                except Exception:  # noqa: BLE001
                    log.exception("web search failed")
            actions = brain.plan_actions(d, apps)
            t3 = time.time()
            wav = voices(pid, d["say"])
            t4 = time.time()
            log.info(json.dumps({"upload_s": round(t1 - t0, 2), "stt_s": round(t2 - t1, 2), "brain_s": round(t3 - t2, 2),
                                 "tts_s": round(t4 - t3, 2), "heard": heard, "persona": pid, "decision": d,
                                 "actions": actions}, ensure_ascii=False))
            import base64
            body = json.dumps({"heard": heard, "persona": pid, "actions": actions,
                               "voice": {"text": d["say"], "format": "wav", "audio": base64.b64encode(wav).decode()},
                               "timing": {"stt_s": round(t2 - t1, 2), "brain_s": round(t3 - t2, 2),
                                          "tts_s": round(t4 - t3, 2)}}, ensure_ascii=False).encode()
            self._send(200, body, "application/json")

        def _send(self, code, body, ctype, headers=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    port = int(os.environ.get("PORT", 8765))
    log.info("edge server on :%d (whisper %s, llm %s)", port, WHISPER_URL, LLM_URL)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
