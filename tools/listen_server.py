"""Small web page to listen to voice samples and approve them. Built for a phone first.

Usage:
  python3 tools/listen_server.py [--host HOST] [--port 8791]

A sample set is a folder data/listen/<set>/ with manifest.json and audio files:
  {"title": "...", "note": "...", "items": [{"text": "...", "clips": [{"label": "Original", "file": "a.mp3"}]}]}
Clips are played with one shared player. The verdict (approve / not yet + note) is saved to
data/listen/verdicts.json. Standard library only.
"""

import argparse
import html
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent / "data" / "listen"
VERDICTS = ROOT / "verdicts.json"
LOCK = threading.Lock()
TYPES = {".mp3": "audio/mpeg", ".wav": "audio/wav", ".ogg": "audio/ogg"}

CSS = """*{box-sizing:border-box}body{margin:0;font:16px/1.4 system-ui,sans-serif;background:#111;color:#eee}
main{max-width:640px;margin:auto;padding:16px 14px 120px}h1{font-size:20px;margin:4px 0 4px}
p.n{color:#999;margin:0 0 14px;font-size:14px}a{color:#8cf;text-decoration:none}
.i{background:#1c1c1c;border-radius:10px;padding:12px;margin:10px 0}.t{margin:0 0 10px}
.c{display:flex;gap:8px;flex-wrap:wrap}button{font:inherit;border:0;border-radius:8px;padding:10px 14px;
background:#2a2a2a;color:#eee;cursor:pointer;min-height:44px}button.on{background:#2f6fde}
.bar{position:fixed;left:0;right:0;bottom:0;background:#161616;border-top:1px solid #2a2a2a;padding:10px 14px}
.bar div{max-width:640px;margin:auto;display:flex;gap:8px}.bar input{flex:1;min-width:0;font:inherit;padding:10px;
border-radius:8px;border:1px solid #333;background:#111;color:#eee}.ok{background:#1f7a3f}.no{background:#7a2a1f}
.s{font-size:14px;color:#9c9}li{margin:10px 0}"""

JS = """const a=new Audio();let cur;
function play(b){if(cur)cur.classList.remove('on');if(cur===b&&!a.paused){a.pause();cur=null;return}
a.src=b.dataset.src;a.play();b.classList.add('on');cur=b}
a.onended=()=>{if(cur)cur.classList.remove('on');cur=null};
async function verdict(v){const r=await fetch(location.pathname+'/verdict',{method:'POST',
body:JSON.stringify({verdict:v,note:document.getElementById('note').value})});
document.getElementById('st').textContent=r.ok?'Saved: '+v:'Save failed'}"""


def load_verdicts() -> dict:
    return json.loads(VERDICTS.read_text()) if VERDICTS.exists() else {}


def page(title: str, body: str, script: bool = False) -> bytes:
    js = f"<script>{JS}</script>" if script else ""
    return (f"<!doctype html><html><head><meta charset=utf-8><meta name=viewport content='width=device-width,"
            f"initial-scale=1'><title>{html.escape(title)}</title><style>{CSS}</style></head>"
            f"<body><main>{body}</main>{js}</body></html>").encode()


def index() -> bytes:
    verdicts = load_verdicts()
    rows = []
    for d in sorted((p for p in ROOT.iterdir() if (p / "manifest.json").exists()), key=lambda p: -p.stat().st_mtime):
        m = json.loads((d / "manifest.json").read_text())
        v = verdicts.get(d.name, {}).get("verdict", "waiting")
        rows.append(f"<li><a href='/s/{d.name}'>{html.escape(m.get('title', d.name))}</a> <span class=s>{v}</span></li>")
    return page("Listen", "<h1>Listen</h1><ul>" + "".join(rows) + "</ul>")


def sample_set(name: str) -> bytes | None:
    d = ROOT / name
    if not (d / "manifest.json").exists() or "/" in name or name.startswith("."):
        return None
    m = json.loads((d / "manifest.json").read_text())
    items = []
    for it in m["items"]:
        clips = "".join(f"<button data-src='/a/{name}/{html.escape(c['file'])}' onclick='play(this)'>"
                        f"▶ {html.escape(c['label'])}</button>" for c in it["clips"])
        items.append(f"<div class=i><p class=t>{html.escape(it['text'])}</p><div class=c>{clips}</div></div>")
    v = load_verdicts().get(name, {})
    status = f"Saved: {v['verdict']}" if v else ""
    bar = ("<div class=bar><div><input id=note placeholder='Note (optional)' value='"
           f"{html.escape(v.get('note', ''))}'><button class=ok onclick=\"verdict('approved')\">Approve</button>"
           "<button class=no onclick=\"verdict('not yet')\">Not yet</button></div>"
           f"<div><span id=st class=s>{status}</span></div></div>")
    body = (f"<a href='/'>← all</a><h1>{html.escape(m.get('title', name))}</h1>"
            f"<p class=n>{html.escape(m.get('note', ''))}</p>" + "".join(items) + bar)
    return page(m.get("title", name), body, script=True)


class Handler(BaseHTTPRequestHandler):
    def send(self, code: int, data: bytes, ctype: str = "text/html; charset=utf-8", cache: bool = False):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "max-age=86400" if cache else "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = unquote(self.path.split("?")[0])
        if path == "/":
            return self.send(200, index())
        if path.startswith("/s/"):
            out = sample_set(path[3:])
            return self.send(200, out) if out else self.send(404, b"not found")
        if path.startswith("/a/"):
            f = (ROOT / path[3:]).resolve()
            if f.is_file() and ROOT.resolve() in f.parents and f.suffix in TYPES:
                return self.send(200, f.read_bytes(), TYPES[f.suffix], cache=True)
        self.send(404, b"not found")

    def do_POST(self):
        path = unquote(self.path)
        if not (path.startswith("/s/") and path.endswith("/verdict")):
            return self.send(404, b"not found")
        name = path[3:-len("/verdict")]
        if not (ROOT / name / "manifest.json").exists() or "/" in name:
            return self.send(404, b"not found")
        body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 4096)) or b"{}")
        with LOCK:
            v = load_verdicts()
            v[name] = {"verdict": str(body.get("verdict", ""))[:20], "note": str(body.get("note", ""))[:500],
                       "time": time.strftime("%F %T")}
            VERDICTS.write_text(json.dumps(v, indent=1))
        self.send(200, b"ok", "text/plain")

    def log_message(self, *args):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8791)
    args = ap.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    print(f"http://{args.host}:{args.port}/")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
