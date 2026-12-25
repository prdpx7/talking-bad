"""Voice server for the TV app.

POST /voice   body: 16 kHz mono 16-bit PCM, usually chunked while the user speaks.
              reply: WAV audio, plus URL-encoded X-Transcript and X-Reply headers.
GET  /health  returns "ok".

Steps: Moonshine speech-to-text (sherpa-onnx) -> rule-based intent -> adb command on the TV
-> Piper text-to-speech. The TV's address is the address the request came from.

Settings (environment variables):
  STT_MODEL    Moonshine model folder (default /models/moonshine-base-en)
  STT_THREADS  CPU threads for speech-to-text (default 4)
  VOICE        Piper voice .onnx file (default /models/piper/en_US-lessac-medium.onnx)
  PORT         HTTP port (default 8765)
"""

import io
import json
import logging
import os
import threading
import time
import urllib.parse
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import sherpa_onnx
from piper_tts import PiperVoice

import intents
import tv

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("voice")

STT_MODEL = os.environ.get("STT_MODEL", "/models/moonshine-base-en")
STT_THREADS = int(os.environ.get("STT_THREADS", "4"))
VOICE = os.environ.get("VOICE", "/models/piper/en_US-lessac-medium.onnx")
PORT = int(os.environ.get("PORT", "8765"))
stt = sherpa_onnx.OfflineRecognizer.from_moonshine(
    preprocessor=f"{STT_MODEL}/preprocess.onnx",
    encoder=f"{STT_MODEL}/encode.int8.onnx",
    uncached_decoder=f"{STT_MODEL}/uncached_decode.int8.onnx",
    cached_decoder=f"{STT_MODEL}/cached_decode.int8.onnx",
    tokens=f"{STT_MODEL}/tokens.txt",
    num_threads=STT_THREADS,
)
tts = PiperVoice.load(VOICE)
log.info("loaded stt=%s voice=%s", STT_MODEL, VOICE)


def read_chunked(rfile) -> bytes:
    body = bytearray()
    while True:
        line = rfile.readline()
        if not line:  # client hung up mid-stream (it heard no speech and gave up)
            return bytes(body)
        size = int(line.split(b";")[0].strip(), 16)
        if size == 0:
            rfile.readline()
            return bytes(body)
        body += rfile.read(size)
        rfile.readline()


def transcribe(pcm: bytes) -> str:
    audio = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
    stream = stt.create_stream()
    stream.accept_waveform(16000, audio)
    stt.decode_stream(stream)
    return stream.result.text.strip()


def speak(text: str) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        tts.synthesize_wav(text, w)
    return buf.getvalue()


def act(host: str, intent: intents.Intent) -> None:
    try:
        commands = list(intent.commands)
        if intent.volume_delta:
            level = max(0, min(100, tv.current_volume(host) + intent.volume_delta))
            commands.append(f"{intents.VOLUME} --set {level}")
        for c in commands:
            tv.shell(host, c)
    except Exception:
        log.exception("action %s failed", intent.name)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self._send(200, b"ok", "text/plain")
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/voice":
            self.send_error(404)
            return
        t0 = time.time()
        if "chunked" in self.headers.get("Transfer-Encoding", ""):
            pcm = read_chunked(self.rfile)
        else:
            pcm = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        t1 = time.time()
        if not pcm:
            return
        heard = transcribe(pcm)
        t2 = time.time()
        intent = intents.parse(heard)
        host = self.client_address[0]
        action = threading.Thread(target=act, args=(host, intent))
        action.start()  # runs while the reply is synthesized
        wav = speak(intent.reply)
        t3 = time.time()
        log.info(json.dumps({"audio_s": round(len(pcm) / 32000, 2), "upload_s": round(t1 - t0, 2),
                             "stt_s": round(t2 - t1, 2), "tts_s": round(t3 - t2, 2), "heard": heard,
                             "intent": intent.name, "tv": host}))
        self._send(200, wav, "audio/wav", {"X-Transcript": urllib.parse.quote(heard),
                                           "X-Reply": urllib.parse.quote(intent.reply)})

    def _send(self, code, body, ctype, headers=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    log.info("listening on :%d", PORT)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
