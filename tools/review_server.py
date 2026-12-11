"""Small web page to listen to voice data and mark it. Built to be light on a phone.

Usage:
  python3 tools/review_server.py [--host HOST] [--port 8790]

Pages:
  /                index of review folders and teacher samples
  /r/<folder>      clips from data/review/<folder>/, 20 per page; mark ok / wrong / bad
  /t/<character>   teacher samples from data/teacher-samples/<character>/; pick the best per sentence

Audio is sent as small mono MP3 (made with ffmpeg, cached in data/.review-cache/). One shared
player per page; marking a clip plays the next one. Marks go to data/review/marks.json.
Standard library only (plus the ffmpeg command).
"""

import argparse
import gzip
import html
import json
import re
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

DATA = Path(__file__).resolve().parent.parent / "data"
ROOTS = {"review": DATA / "review", "teacher": DATA / "teacher-samples"}
CACHE = DATA / ".review-cache"
MARKS = ROOTS["review"] / "marks.json"
PAGE_SIZE = 20
STYLES = ("excited", "calm", "cold")  # sample file names end in _<style>_<sentence>_<take>
LOCK = threading.Lock()

CSS = """
*{box-sizing:border-box}body{font:16px/1.35 system-ui,sans-serif;margin:0 auto;max-width:720px;padding:.6rem .6rem 5rem;color:#222}
a{color:#06c}h1{font-size:1.25rem;margin:.4rem 0}h2{font-size:1.05rem;margin:1.2rem 0 .3rem}
.c{display:grid;grid-template-columns:3rem 1fr;gap:.2rem .5rem;padding:.55rem 0;border-bottom:1px solid #e4e4e4}
.c.playing{background:#fff7d6}.t small{display:block;color:#888;font-size:.75rem}
.b{grid-column:1/-1;display:flex;gap:.4rem;flex-wrap:wrap}
button{font:inherit;border:1px solid #bbb;background:#fff;border-radius:6px;padding:.35rem .8rem;min-width:3rem}
button.pl{font-size:1.1rem;padding:.3rem 0;width:3rem;height:2.6rem}button.on{background:#222;color:#fff;border-color:#222}
.nav{display:flex;gap:1rem;margin:.8rem 0}pre{white-space:pre-wrap;font-size:.75rem;background:#f4f4f4;padding:.4rem}
audio{position:fixed;left:0;right:0;bottom:0;width:100%;background:#eee}
"""

JS = """
const P=document.getElementById('p');let cur=null;
function play(row,src){if(cur)cur.classList.remove('playing');cur=row;row.classList.add('playing');P.src=src||row.dataset.src;P.play()}
async function mark(btn){const row=btn.closest('[data-key]');const value=btn.classList.contains('on')?'':btn.textContent;
 const r=await fetch('/mark',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({key:row.dataset.key,value})});
 if(!r.ok){alert('save failed');return}
 row.querySelectorAll('button.m').forEach(b=>b.classList.toggle('on',b===btn&&value!==''));
 const next=row.nextElementSibling;
 if(value&&row.dataset.src&&next&&next.dataset.src){play(next);next.scrollIntoView({block:'center',behavior:'smooth'})}}
"""


def load_marks() -> dict:
    return json.loads(MARKS.read_text()) if MARKS.exists() else {}


def audio_url(root: str, path: Path) -> str:
    rel = path.relative_to(ROOTS[root])
    return f"/a/{root}/{quote(str(rel.with_suffix('.mp3')))}?v={int(path.stat().st_mtime)}"


def mark_buttons(options, current) -> str:
    return "".join(f"<button class='m{' on' if o == current else ''}' onclick='mark(this)'>{html.escape(o)}</button>"
                   for o in options)


def page(title: str, body: str) -> str:
    return (f"<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            f"<title>{html.escape(title)}</title><style>{CSS}</style><a href='/'>index</a><h1>{html.escape(title)}</h1>"
            f"{body}<audio id=p controls preload=none></audio><script>{JS}</script>")


def folder_lines(folder: Path) -> list[tuple[str, str, str]]:
    out = []
    lst = folder / "list.txt"
    for line in lst.read_text().splitlines() if lst.exists() else []:
        f = line.split(None, 2)
        if len(f) >= 2 and (folder / f[0]).exists():
            out.append((f[0], f[1], f[2] if len(f) > 2 else ""))
    return out


def index_page() -> str:
    marks = load_marks()
    parts = ["<h2>Dataset clips</h2><p>Mark <b>wrong</b> for a different person, <b>bad</b> for noise, "
             "overlap or cut-off words, <b>ok</b> if good. Catchphrase folders join training only when marked ok. "
             "<b>ref</b>: a great clip that the voice should copy (energetic and phrase folders: excited style; "
             "plain folder: calm style).</p>"]
    for folder in sorted(p for p in ROOTS["review"].iterdir() if p.is_dir()):
        n = len(folder_lines(folder))
        done = sum(1 for k in marks if k.startswith(f"clip/{folder.name}/"))
        parts.append(f"<div class=c style='grid-template-columns:1fr'><a href='/r/{quote(folder.name)}'>"
                     f"{html.escape(folder.name)}</a><small>{done} of {n} marked</small></div>")
    parts.append("<h2>Teacher samples</h2>")
    for char in sorted(p.name for p in ROOTS["teacher"].iterdir() if p.is_dir()):
        parts.append(f"<div class=c style='grid-template-columns:1fr'><a href='/t/{quote(char)}'>{html.escape(char)}</a></div>")
    return page("Voice review", "".join(parts))


def folder_page(name: str, pageno: int) -> str | None:
    folder = ROOTS["review"] / name
    if not folder.is_dir() or folder.parent != ROOTS["review"]:
        return None
    lines, marks = folder_lines(folder), load_marks()
    pages = max(1, -(-len(lines) // PAGE_SIZE))
    pageno = min(max(1, pageno), pages)
    parts = []
    for wav, meta, text in lines[(pageno - 1) * PAGE_SIZE: pageno * PAGE_SIZE]:
        key = f"clip/{name}/{wav}"
        parts.append(f"<div class=c data-key='{html.escape(key)}' data-src='{audio_url('review', folder / wav)}'>"
                     f"<button class=pl onclick='play(this.parentElement)'>&#9654;</button>"
                     f"<div class=t>{html.escape(text)}<small>{html.escape(wav[:-4])} {html.escape(meta)}</small></div>"
                     f"<div class=b>{mark_buttons(['ok', 'wrong', 'bad', 'ref'], marks.get(key))}</div></div>")
    nav = "<div class=nav>"
    if pageno > 1:
        nav += f"<a href='?p={pageno - 1}'>&larr; prev</a>"
    nav += f"<span>page {pageno} of {pages}</span>"
    if pageno < pages:
        nav += f"<a href='?p={pageno + 1}'>next &rarr;</a>"
    nav += "</div>"
    done = sum(1 for k in marks if k.startswith(f"clip/{name}/"))
    return page(f"{name} ({done} of {len(lines)} marked)", nav + "".join(parts) + nav)


def teacher_page(char: str) -> str | None:
    folder = ROOTS["teacher"] / char
    if not folder.is_dir() or folder.parent != ROOTS["teacher"]:
        return None
    marks = load_marks()
    parts = ["<p>Tap a number to play that take. Pick the label that sounds most like the character.</p>"]
    refs = sorted(folder.glob("reference*.wav"))
    if refs:
        parts.append("<div class=c style='grid-template-columns:1fr'><div class=b>" + "".join(
            f"<button onclick=\"play(this.closest('.c'),'{audio_url('teacher', r)}')\">&#9654; {html.escape(r.stem)}</button>"
            for r in refs) + "</div></div>")
    if (folder / "scores.txt").exists():
        parts.append(f"<pre>{html.escape((folder / 'scores.txt').read_text())}</pre>")
    pattern = re.compile(r"^(.+?)_(\d+)(?:_(\d+))?$")
    groups: dict[tuple[str, int], dict[str, list[Path]]] = {}
    for f in sorted(folder.glob("*.wav")):
        m = pattern.match(f.stem)
        if not m or m.group(1).startswith("reference"):
            continue
        label = m.group(1)
        kind = label.rsplit("_", 1)[1] if label.rsplit("_", 1)[-1] in STYLES else (
            "hindi" if label in ("hi", "mix", "roman") else "plain")
        groups.setdefault((kind, int(m.group(2))), {}).setdefault(label.removesuffix(f"_{kind}"), []).append(f)
    texts = json.loads((folder / "texts.json").read_text()) if (folder / "texts.json").exists() else {}
    order = {"excited": 0, "calm": 1, "cold": 2, "hindi": 3, "plain": 4}
    for kind, k in sorted(groups, key=lambda g: (order.get(g[0], 9), g[1])):
        labels = groups[(kind, k)]
        key = f"best/{char}/{kind}/{k}"
        said = texts.get(kind, [])
        line = html.escape(said[k - 1]).replace(" | ", "<br>") if k <= len(said) else ""
        parts.append(f"<h2>{kind} sentence {k}</h2><p>{line}</p><div data-key='{html.escape(key)}'>")
        for label in sorted(labels):
            takes = "".join(f"<button onclick=\"play(this.closest('.c'),'{audio_url('teacher', f)}')\">{n}</button>"
                            for n, f in enumerate(labels[label], 1))
            parts.append(f"<div class=c style='grid-template-columns:5rem 1fr'><b>{html.escape(label)}</b>"
                         f"<div class=b style='grid-column:auto'>{takes}</div></div>")
        parts.append(f"<div class=b style='padding:.4rem 0'>best: {mark_buttons(sorted(labels), marks.get(key))}</div></div>")
    return page(f"{char} teacher samples", "".join(parts))


def mp3_for(root: str, rel: str) -> Path | None:
    base = ROOTS[root].resolve()
    wav = (base / rel).with_suffix(".wav").resolve()
    if not wav.is_relative_to(base) or not wav.is_file():
        return None
    out = CACHE / root / Path(rel).with_suffix(".mp3")
    if not out.exists() or out.stat().st_mtime < wav.stat().st_mtime:
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-ac", "1", "-ar", "22050",
                        "-b:a", "40k", "-f", "mp3", str(tmp)], check=True)
        tmp.replace(out)
    return out


class Handler(BaseHTTPRequestHandler):
    def send(self, code: int, body: bytes, kind: str = "text/html; charset=utf-8", cache: str = "no-store") -> None:
        if kind.startswith("text/") and "gzip" in self.headers.get("Accept-Encoding", ""):
            body = gzip.compress(body)
            gz = True
        else:
            gz = False
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        if gz:
            self.send_header("Content-Encoding", "gzip")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        url = urlparse(self.path)
        path = unquote(url.path)
        body = None
        if path == "/":
            body = index_page()
        elif path.startswith("/r/"):
            body = folder_page(path[3:], int((parse_qs(url.query).get("p") or ["1"])[0] or 1))
        elif path.startswith("/t/"):
            body = teacher_page(path[3:])
        elif path.startswith("/a/"):
            _, _, root, rel = path.split("/", 3)
            mp3 = mp3_for(root, rel) if root in ROOTS and rel.endswith(".mp3") else None
            if mp3:
                return self.send(200, mp3.read_bytes(), "audio/mpeg", "max-age=86400")
        if body is None:
            return self.send(404, b"not found", "text/plain")
        self.send(200, body.encode())

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/mark":
            return self.send(404, b"not found", "text/plain")
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            key, value = str(data["key"]), str(data["value"])
        except (ValueError, KeyError):
            return self.send(400, b"bad request", "text/plain")
        with LOCK:
            marks = load_marks()
            if value:
                marks[key] = value
            else:
                marks.pop(key, None)
            MARKS.write_text(json.dumps(marks, indent=1, sort_keys=True))
        self.send(200, b"ok", "text/plain")

    def log_message(self, *args) -> None:
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8790)
    args = ap.parse_args()
    print(f"review page on http://{args.host}:{args.port}/", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
